import os
import math
import random
import numpy as np
from tqdm import tqdm
import json
from collections import defaultdict
from itertools import product, permutations
from sentence_transformers import SentenceTransformer
import torch
from torch.utils.data import DataLoader

from generation.data.sequence_dataset import SequenceDataset
from generation.interfaces import SequenceTokenizer
from tokenizer.models.rqvae import RQVAE


class PACETokenizer(SequenceTokenizer):
    """
    Tokenizer for the PACE model.
    
    Uses conflict resolution to ensure all semantic IDs are unique (non-conflicting)
    while maintaining purely semantic tokens. Supports OPQ, RQ-KMeans, and RQ-VAE
    tokenization methods, and provides DRCP route tokens, summary tokens, and
    ambiguity descriptor tokens for the PACE generation pipeline.

    An example when "vq_codebook_size == 256, vq_n_codebooks == 3, n_user_tokens == 2000":
        0: padding
        1-256: digit 1 (semantic)
        257-512: digit 2 (semantic)
        513-768: digit 3 (semantic)
        769-2768: user tokens
        2769: eos

    Args:
        config (dict): The configuration dictionary.
        dataset (SequenceDataset): The dataset object.

    Attributes:
        item2tokens (dict): A dictionary mapping items to their conflict-free semantic ID tokens.
        base_user_token (int): The base token ID for user tokens.
        n_user_tokens (int): The number of user tokens.
        eos_token (int): The end-of-sequence token ID.
    """
    def __init__(self, config: dict, dataset: SequenceDataset):
        super(PACETokenizer, self).__init__(config, dataset)
        self.n_codebook_bits = self._get_codebook_bits(config['vq_codebook_size'])
        self.index_factory = f'OPQ{config["vq_n_codebooks"]},IVF1,PQ{config["vq_n_codebooks"]}x{self.n_codebook_bits}'

        self.user2id = dataset.user2id
        self.id2item = dataset.id_mapping['id2item']
        self.item2tokens = self._init_tokenizer(dataset)
        self.base_user_token = sum(self.codebook_sizes) + 1
        self.n_user_tokens = self.config['n_user_tokens']
        # Summary tokens  (always on, 2 tokens)
        self.n_summary_tokens = 2
        self.summary_token_position = self.config.get('summary_token_position', 'tail')

        # DRCP route tokens  (always on, 1 seen + 1 fallback)
        self.n_seen_route_tokens = 1
        self.seen_route_source = 'c1_count_recent'
        self.seen_route_recent_window = int(self.config.get('seen_route_recent_window', 5))
        self.n_fallback_route_tokens = 1
        self.fallback_route_source = 'last_c2_transition'

        # Route anchor (role-split, always on)
        self.route_anchor_position = self.config.get('route_anchor_position', 'tail')
        self.n_route_anchor_tokens = 2

        # ---- vocab layout --------------------------------------------------
        # padding (0) | digit1..digitK | user | summary(2) | seen(257) | fallback(257) | eos
        self.base_summary_token = self.base_user_token + self.n_user_tokens
        self.route_anchor_bucket_size = self.codebook_sizes[0] + 1
        self.base_route_anchor_token = self.base_summary_token + self.n_summary_tokens
        self.eos_token = self.base_route_anchor_token + self.n_route_anchor_tokens * self.route_anchor_bucket_size
        self.global_next_c1_counts = {}
        self.global_total_next_c1 = 1
        self.global_ranked_c1_tokens = []
        self.fallback_ranked_c1_by_c2 = {}
        self.fallback_next_c1_counts = {}
        self.fallback_total_by_c2 = {}
        self._build_fallback_route_tables(dataset)

        self.log(
            f'[TOKENIZER] PACE vocab layout: '
            f'summary={self.n_summary_tokens} '
            f'seen_route=1 fallback_route=1 '
            f'seen_src={self.seen_route_source} fb_src={self.fallback_route_source} '
            f'vocab_size={self.eos_token + 1}'
        )

    def _encode_sent_emb(self, dataset: SequenceDataset, output_path: str):
        """
        Encodes the sentence embeddings for the given dataset and saves them to the specified output path.

        Args:
            dataset (SequenceDataset): The dataset containing the sentences to encode.
            output_path (str): The path to save the encoded sentence embeddings.

        Returns:
            numpy.ndarray: The encoded sentence embeddings.
        """
        assert self.config['metadata'] == 'sentence', \
            'This method only supports sentence metadata. Use _encode_multi_group_sent_emb for sentence_multi_group.'

        meta_sentences = [] # 1-base, meta_sentences[0] -> item_id = 1
        for i in range(1, dataset.n_items):
            meta_sentences.append(dataset.item2meta[dataset.id_mapping['id2item'][i]])

        if os.path.isdir(self.config['sent_emb_model']) or \
            'sentence-transformers' in self.config['sent_emb_model']:
            sent_emb_model = SentenceTransformer(
                self.config['sent_emb_model']
            ).to(self.config['device'])

            sent_embs = sent_emb_model.encode(
                meta_sentences,
                convert_to_numpy=True,
                batch_size=self.config['sent_emb_batch_size'],
                show_progress_bar=True,
                device=self.config['device']
            )
        else:
            raise ValueError(
                'Unsupported sent_emb_model. Use a local encoder path or a sentence-transformers model.'
            )

        sent_embs.tofile(output_path)
        return sent_embs

    def _resolve_conflicts(self, item2sem_ids: dict, vq_centroids: np.ndarray = None) -> dict:
        """Dispatcher for conflict resolution based on vq_method."""
        if not item2sem_ids:
            self.log('[TOKENIZER] No semantic IDs to check for conflicts.')
            return {}

        vq_method = self.config.get('vq_method', 'opq')
        
        # Log a random sample of semantic IDs for quick inspection
        total_items = len(item2sem_ids)
        sample_size = min(3, total_items)
        sample_pairs = random.sample(list(item2sem_ids.items()), sample_size)
        sample_msg = ', '.join([f'{item}: {sem_id}' for item, sem_id in sample_pairs])
        self.log(f'[TOKENIZER] Sample semantic IDs (showing {sample_size}/{total_items}): {sample_msg}')

        # Detect conflicts
        sem_id2items = defaultdict(list)
        for item, sem_id in item2sem_ids.items():
            key = tuple(sem_id)
            sem_id2items[key].append(item)

        conflict_groups = {key: items for key, items in sem_id2items.items() if len(items) > 1}
        conflict_count = sum(len(items) - 1 for items in conflict_groups.values())

        if conflict_count:
            self.log(
                f'[TOKENIZER] Semantic ID conflicts detected: {conflict_count} conflicts '
                f'across {len(conflict_groups)} semantic ID patterns.'
            )
            preview = list(conflict_groups.items())[:3]
            preview_msg = ', '.join([f'{sem_id} -> {items}' for sem_id, items in preview])
            self.log(f'[TOKENIZER] Conflict samples (up to 3): {preview_msg}')
        else:
            self.log('[TOKENIZER] Semantic ID conflicts detected: 0.')
            return dict(item2sem_ids)

        # Dispatch to method-specific conflict resolution
        if vq_method == 'opq':
            if vq_centroids is None:
                raise ValueError('vq_centroids is required for opq conflict resolution')
            if vq_centroids.shape[0] != self.n_digit:
                raise ValueError(f'VQ centroid dimension mismatch: {vq_centroids.shape[0]} vs {self.n_digit}')
            return self._resolve_conflicts_opq(item2sem_ids, conflict_groups, vq_centroids)
        elif vq_method == 'rqkmeans':
            if vq_centroids is None:
                raise ValueError('vq_centroids is required for rqkmeans conflict resolution')
            if vq_centroids.shape[0] != self.n_digit:
                raise ValueError(f'VQ centroid dimension mismatch: {vq_centroids.shape[0]} vs {self.n_digit}')
            return self._resolve_conflicts_rqkmeans(item2sem_ids, conflict_groups, vq_centroids)
        elif vq_method == 'rqvae':
            if vq_centroids is None:
                raise ValueError('vq_centroids is required for rqvae conflict resolution')
            if vq_centroids.shape[0] != self.n_digit:
                raise ValueError(f'VQ centroid dimension mismatch: {vq_centroids.shape[0]} vs {self.n_digit}')
            return self._resolve_conflicts_rqvae(item2sem_ids, conflict_groups, vq_centroids)
        else:
            raise ValueError(f'Unknown vq_method: {vq_method}. Supported methods: opq, rqkmeans, rqvae')

    def _resolve_conflicts_opq(self, item2sem_ids: dict, conflict_groups: dict, vq_centroids: np.ndarray) -> dict:
        """Resolve conflicts for OPQ method by reassigning digits with minimal centroid drift."""
        self.log('[TOKENIZER] Resolving conflicts using OPQ method...')
        
        # Track which semantic IDs are used
        used_semantic_ids = set(tuple(sem_id) for sem_id in item2sem_ids.values())
        
        # Process each conflict group
        resolved_item2sem_ids = dict(item2sem_ids)
        n_resolved = 0
        
        for conflict_sem_id, conflict_items in tqdm(conflict_groups.items(), desc='Resolving conflicts'):
            # Keep the first item with its original semantic ID
            # Reassign the rest
            for item_idx, item in enumerate(conflict_items[1:], start=1):
                # Find top 5 closest tokens for each digit based on inner product
                top_k_per_digit = []
                for digit_idx in range(self.n_digit):
                    original_token = conflict_sem_id[digit_idx]
                    original_centroid = vq_centroids[digit_idx, original_token]
                    
                    # Calculate inner product distances to all centroids in this digit
                    all_centroids = vq_centroids[digit_idx]  # shape: (K, dsub)
                    inner_products = np.dot(all_centroids, original_centroid)  # shape: (K,)
                    
                    # Get top 5 closest tokens (highest inner product)
                    top_k_indices = np.argsort(-inner_products)[:5]  # descending order
                    top_k_per_digit.append(top_k_indices.tolist())

                # Enumerate all combinations (5^n_digit possibilities)
                best_sem_id = None
                best_distance = float('inf')

                for candidate_tokens in product(*top_k_per_digit):
                    candidate_sem_id = tuple(candidate_tokens)
                    
                    # Skip if already used
                    if candidate_sem_id in used_semantic_ids:
                        continue
                    
                    # Calculate total distance (sum of negative inner products)
                    total_distance = 0.0
                    for digit_idx in range(self.n_digit):
                        original_token = conflict_sem_id[digit_idx]
                        candidate_token = candidate_tokens[digit_idx]

                        original_centroid = vq_centroids[digit_idx, original_token]
                        candidate_centroid = vq_centroids[digit_idx, candidate_token]

                        # Distance is negative inner product (we want to maximize inner product)
                        distance = -np.dot(original_centroid, candidate_centroid)
                        total_distance += distance

                    if total_distance < best_distance:
                        best_distance = total_distance
                        best_sem_id = candidate_sem_id

                if best_sem_id is not None:
                    # Update the semantic ID for this item
                    resolved_item2sem_ids[item] = best_sem_id
                    used_semantic_ids.add(best_sem_id)
                    n_resolved += 1
                else:
                    self.log(f'[TOKENIZER] Warning: Could not find conflict-free semantic ID for item {item}')

        self.log(f'[TOKENIZER] Successfully resolved {n_resolved} conflicts.')
        return resolved_item2sem_ids

    def _resolve_conflicts_rqkmeans(self, item2sem_ids: dict, conflict_groups: dict, vq_centroids: np.ndarray) -> dict:
        """
        Resolve conflicts for RQ K-means method by reassigning digits with minimal centroid drift.
        
        Note: RQ (Residual Quantization) differs from PQ in that:
        - RQ centroids have shape (M, K, D) where D is the full embedding dimension
        - RQ reconstructs vectors by summing centroids: x' = sum(centroids[i][code[i]])
        - We use L2 distance between reconstructed vectors to find the best alternative
        """
        self.log('[TOKENIZER] Resolving conflicts using RQ K-means method...')
        
        # Track which semantic IDs are used
        used_semantic_ids = set(tuple(sem_id) for sem_id in item2sem_ids.values())
        
        # Process each conflict group
        resolved_item2sem_ids = dict(item2sem_ids)
        n_resolved = 0
        
        for conflict_sem_id, conflict_items in tqdm(conflict_groups.items(), desc='Resolving conflicts'):
            # Compute the original reconstructed vector
            original_recon = np.zeros(vq_centroids.shape[-1], dtype=np.float32)
            for digit_idx in range(self.n_digit):
                original_recon += vq_centroids[digit_idx, conflict_sem_id[digit_idx]]
            
            # Keep the first item with its original semantic ID
            # Reassign the rest
            for item_idx, item in enumerate(conflict_items[1:], start=1):
                # Find top 5 closest tokens for each digit based on L2 distance to original centroid
                top_k_per_digit = []
                for digit_idx in range(self.n_digit):
                    original_token = conflict_sem_id[digit_idx]
                    original_centroid = vq_centroids[digit_idx, original_token]
                    
                    # Calculate L2 distances to all centroids in this digit
                    all_centroids = vq_centroids[digit_idx]  # shape: (K, D)
                    diff = all_centroids - original_centroid[None, :]  # shape: (K, D)
                    l2_distances = np.sum(diff * diff, axis=1)  # shape: (K,)
                    
                    # Get top 5 closest tokens (smallest L2 distance)
                    top_k_indices = np.argsort(l2_distances)[:5]
                    top_k_per_digit.append(top_k_indices.tolist())

                # Enumerate all combinations (5^n_digit possibilities)
                best_sem_id = None
                best_distance = float('inf')

                for candidate_tokens in product(*top_k_per_digit):
                    candidate_sem_id = tuple(candidate_tokens)
                    
                    # Skip if already used
                    if candidate_sem_id in used_semantic_ids:
                        continue
                    
                    # Compute reconstructed vector for candidate
                    candidate_recon = np.zeros(vq_centroids.shape[-1], dtype=np.float32)
                    for digit_idx in range(self.n_digit):
                        candidate_recon += vq_centroids[digit_idx, candidate_tokens[digit_idx]]
                    
                    # Calculate L2 distance between original and candidate reconstructions
                    total_distance = np.sum((original_recon - candidate_recon) ** 2)

                    if total_distance < best_distance:
                        best_distance = total_distance
                        best_sem_id = candidate_sem_id

                if best_sem_id is not None:
                    # Update the semantic ID for this item
                    resolved_item2sem_ids[item] = best_sem_id
                    used_semantic_ids.add(best_sem_id)
                    n_resolved += 1
                else:
                    self.log(f'[TOKENIZER] Warning: Could not find conflict-free semantic ID for item {item}')

        self.log(f'[TOKENIZER] Successfully resolved {n_resolved} conflicts.')
        return resolved_item2sem_ids

    def _resolve_conflicts_rqvae(self, item2sem_ids: dict, conflict_groups: dict, vq_centroids: np.ndarray) -> dict:
        """
        Resolve conflicts for RQ-VAE method by reassigning digits with minimal reconstruction drift.
        
        RQ-VAE uses residual quantization similar to RQ K-means, where:
        - Centroids have shape (M, K, D) where D is the latent dimension from the encoder
        - Reconstructed vectors are computed by summing centroids: x' = sum(centroids[i][code[i]])
        - We use L2 distance between reconstructed vectors to find the best alternative
        
        This method is functionally equivalent to _resolve_conflicts_rqkmeans since both
        use residual quantization, but is separated for clarity and potential future customization.
        """
        self.log('[TOKENIZER] Resolving conflicts using RQ-VAE method...')
        
        # Track which semantic IDs are used
        used_semantic_ids = set(tuple(sem_id) for sem_id in item2sem_ids.values())
        
        # Process each conflict group
        resolved_item2sem_ids = dict(item2sem_ids)
        n_resolved = 0
        
        for conflict_sem_id, conflict_items in tqdm(conflict_groups.items(), desc='Resolving conflicts'):
            # Compute the original reconstructed vector (sum of centroids)
            original_recon = np.zeros(vq_centroids.shape[-1], dtype=np.float32)
            for digit_idx in range(self.n_digit):
                original_recon += vq_centroids[digit_idx, conflict_sem_id[digit_idx]]
            
            # Keep the first item with its original semantic ID
            # Reassign the rest
            for item_idx, item in enumerate(conflict_items[1:], start=1):
                # Find top 5 closest tokens for each digit based on L2 distance to original centroid
                top_k_per_digit = []
                for digit_idx in range(self.n_digit):
                    original_token = conflict_sem_id[digit_idx]
                    original_centroid = vq_centroids[digit_idx, original_token]
                    
                    # Calculate L2 distances to all centroids in this digit
                    all_centroids = vq_centroids[digit_idx]  # shape: (K, D)
                    diff = all_centroids - original_centroid[None, :]  # shape: (K, D)
                    l2_distances = np.sum(diff * diff, axis=1)  # shape: (K,)
                    
                    # Get top 5 closest tokens (smallest L2 distance)
                    top_k_indices = np.argsort(l2_distances)[:5]
                    top_k_per_digit.append(top_k_indices.tolist())

                # Enumerate all combinations (5^n_digit possibilities)
                best_sem_id = None
                best_distance = float('inf')

                for candidate_tokens in product(*top_k_per_digit):
                    candidate_sem_id = tuple(candidate_tokens)
                    
                    # Skip if already used
                    if candidate_sem_id in used_semantic_ids:
                        continue
                    
                    # Compute reconstructed vector for candidate
                    candidate_recon = np.zeros(vq_centroids.shape[-1], dtype=np.float32)
                    for digit_idx in range(self.n_digit):
                        candidate_recon += vq_centroids[digit_idx, candidate_tokens[digit_idx]]
                    
                    # Calculate L2 distance between original and candidate reconstructions
                    total_distance = np.sum((original_recon - candidate_recon) ** 2)

                    if total_distance < best_distance:
                        best_distance = total_distance
                        best_sem_id = candidate_sem_id

                if best_sem_id is not None:
                    # Update the semantic ID for this item
                    resolved_item2sem_ids[item] = best_sem_id
                    used_semantic_ids.add(best_sem_id)
                    n_resolved += 1
                else:
                    self.log(f'[TOKENIZER] Warning: Could not find conflict-free semantic ID for item {item}')

        self.log(f'[TOKENIZER] Successfully resolved {n_resolved} conflicts.')
        return resolved_item2sem_ids

    def _get_items_for_training(self, dataset: SequenceDataset) -> np.ndarray:
        """
        Get a boolean mask indicating which items are used for training.

        Args:
            dataset (SequenceDataset): The dataset containing the item sequences.

        Returns:
            np.ndarray: A boolean mask indicating which items are used for training.
        """
        items_for_training = set()
        for item_seq in dataset.split_data['train']['item_seq']:
            for item in item_seq:
                items_for_training.add(item)
        self.log(f'[TOKENIZER] Items for training: {len(items_for_training)} of {dataset.n_items - 1}')
        mask = np.zeros(dataset.n_items - 1, dtype=bool)
        for item in items_for_training:
            mask[dataset.item2id[item] - 1] = True
        return mask

    def _generate_semantic_id_opq(
        self,
        sent_embs: np.ndarray,
        sem_ids_path: str,
        train_mask: np.ndarray
    ) -> None:
        """
        Generates semantic IDs using the Faiss library and saves them to a file.

        Args:
            sent_embs (np.ndarray): The sentence embeddings.
            sem_ids_path (str): The path to save the semantic IDs.
            train_mask (np.ndarray): A boolean mask indicating which items are used for training.

        Returns:
            None
        """
        import faiss
        faiss.omp_set_num_threads(self.config['faiss_omp_num_threads'])
        index = faiss.index_factory(
            sent_embs.shape[1],
            self.index_factory,
            faiss.METRIC_INNER_PRODUCT
        )
        self.log(f'[TOKENIZER] Training index...')
        index.train(sent_embs[train_mask])
        index.add(sent_embs)

        ivf_index = faiss.downcast_index(index.index)
        invlists = faiss.extract_index_ivf(ivf_index).invlists
        ls = invlists.list_size(0)
        pq_codes = faiss.rev_swig_ptr(invlists.get_codes(0), ls * invlists.code_size)
        pq_codes = pq_codes.reshape(-1, invlists.code_size)

        pq = ivf_index.pq
        pq_centroids = faiss.vector_to_array(pq.centroids).reshape(pq.M, pq.ksub, pq.dsub)

        faiss_sem_ids = []
        n_bytes = pq_codes.shape[1]
        for u8code in pq_codes:
            bs = faiss.BitstringReader(faiss.swig_ptr(u8code), n_bytes)
            code = []
            for i in range(self.n_digit):
                code.append(bs.read(self.n_codebook_bits))
            faiss_sem_ids.append(code)
        pq_codes = np.array(faiss_sem_ids)

        item2sem_ids = {}
        for i in range(pq_codes.shape[0]):
            item = self.id2item[i + 1]
            item2sem_ids[item] = tuple(pq_codes[i].tolist())
        conflict_free_item2sem_ids = self._resolve_conflicts(item2sem_ids, pq_centroids)
        self.log(f'[TOKENIZER] Saving semantic IDs to {sem_ids_path}...')
        with open(sem_ids_path, 'w') as f:
            json.dump(conflict_free_item2sem_ids, f)

    def _generate_semantic_id_rqkmeans(
        self,
        sent_embs: np.ndarray,
        sem_ids_path: str,
        train_mask: np.ndarray
    ) -> None:
        """
        Generates semantic IDs using Faiss Residual Quantizer (RQ K-means) and saves them to a file.

        Args:
            sent_embs (np.ndarray): The sentence embeddings.
            sem_ids_path (str): The path to save the semantic IDs.
            train_mask (np.ndarray): A boolean mask indicating which items are used for training.

        Returns:
            None
        """
        n_bits = int(np.log2(self.config['vq_codebook_size']))
        K = self.config['vq_codebook_size']
        M = self.config['vq_n_codebooks']
        D = sent_embs.shape[-1]

        import faiss
        faiss.omp_set_num_threads(self.config['faiss_omp_num_threads'])
        index = faiss.IndexResidualQuantizer(
            D,
            M,
            n_bits,
            faiss.METRIC_INNER_PRODUCT
        )
        self.log(f'[TOKENIZER] Training RQ index...')
        index.train(sent_embs[train_mask])
        index.add(sent_embs)
        
        # Extract RQ centroids: shape (M, K, D)
        # In Faiss, RQ codebooks are stored as a flat array
        rq_centroids_flat = faiss.vector_to_array(index.rq.codebooks)
        rq_centroids = rq_centroids_flat.reshape(M, K, D)
        self.log(f'[TOKENIZER] Extracted RQ centroids with shape: {rq_centroids.shape}')
        
        # Generate semantic IDs
        faiss_sem_ids = []
        uint8_code = index.rq.compute_codes(sent_embs)
        n_bytes = uint8_code.shape[1]
        self.log(f'[TOKENIZER] Generating semantic IDs...')
        for u8_code in uint8_code:
            bs = faiss.BitstringReader(faiss.swig_ptr(u8_code), n_bytes)
            code = []
            for i in range(M):
                code.append(bs.read(n_bits))
            faiss_sem_ids.append(code)
        faiss_sem_ids = np.array(faiss_sem_ids)

        item2sem_ids = {}
        for i in range(faiss_sem_ids.shape[0]):
            item = self.id2item[i + 1]
            item2sem_ids[item] = tuple(faiss_sem_ids[i].tolist())

        # Resolve conflicts using RQ centroids
        self.log("[TOKENIZER] Resolving conflicts for rqkmeans...")
        conflict_free_item2sem_ids = self._resolve_conflicts(item2sem_ids, rq_centroids)

        self.log(f'[TOKENIZER] Saving semantic IDs to {sem_ids_path}...')
        with open(sem_ids_path, 'w') as f:
            json.dump(conflict_free_item2sem_ids, f)

    def _train_rqvae(self, sent_embs: torch.Tensor, model_path: str) -> RQVAE:
        """
        Trains the RQ-VAE model using the given sentence embeddings.

        Args:
            sent_embs (torch.Tensor): Array of sentence embeddings for training.
            model_path (str): Path to save the trained model.

        Returns:
            RQVAE: Trained RQ-VAE model.
        """
        device = self.config['device']

        all_hidden_sizes = [sent_embs.shape[1]] + self.config['rqvae_hidden_sizes']
        num_emb_list = self.config['vq_codebook_size']
        if isinstance(num_emb_list, int):
            num_emb_list = [num_emb_list] * self.config['vq_n_codebooks']
        rqvae_model = RQVAE(
            in_dim=sent_embs.shape[1],
            num_emb_list=num_emb_list,
            e_dim=all_hidden_sizes[-1],
            layers=all_hidden_sizes[1:-1],
            dropout_prob=self.config['rqvae_dropout'],
            bn=False,
            loss_type='mse',
            quant_loss_weight=1.0,
            beta=self.config['rqvae_beta'],
            kmeans_init=True,
            kmeans_iters=self.config.get('kmeans_iters', 100),
            sk_epsilons=[0.0] * self.config['vq_n_codebooks'],
            sk_iters=self.config.get('sk_iters', 50),
        ).to(device)
        self.log(rqvae_model)

        if os.path.exists(model_path):
            self.log(f"[TOKENIZER] Loading RQ-VAE model from {model_path}...")
            saved_state = torch.load(model_path, map_location=device)
            try:
                rqvae_model.load_state_dict(saved_state)
                return rqvae_model
            except RuntimeError:
                self.log(
                    "[TOKENIZER] Existing RQ-VAE checkpoint is incompatible with the unified tokenizer implementation. Retraining.",
                    level='warning',
                )

        batch_size = self.config['rqvae_batch_size']
        num_epochs = self.config['rqvae_epoch']
        verbose = self.config['rqvae_verbose']

        optimizer = torch.optim.Adagrad(rqvae_model.parameters(), lr=self.config['rqvae_lr'])
        dataloader = DataLoader(sent_embs, batch_size=batch_size, shuffle=True)

        self.log("[TOKENIZER] Training RQ-VAE model...")
        rqvae_model.train()
        for epoch in tqdm(range(num_epochs), desc='Training RQ-VAE'):
            total_loss = 0.0
            total_rec_loss = 0.0
            total_quant_loss = 0.0
            for x_batch in dataloader:
                x_batch = x_batch.to(device)
                optimizer.zero_grad()
                recon_x, quant_loss, _ = rqvae_model(x_batch, use_sk=False)
                loss, reconstruction_mse_loss = rqvae_model.compute_loss(
                    recon_x, quant_loss, xs=x_batch
                )
                loss.backward()
                optimizer.step()
                total_loss += loss.detach().cpu().item()
                total_rec_loss += reconstruction_mse_loss.detach().cpu().item()
                total_quant_loss += quant_loss.detach().cpu().item()

            if (epoch + 1) % verbose == 0:
                self.log(
                    f"[TOKENIZER] RQ-VAE training\n"
                    f"\tEpoch [{epoch+1}/{num_epochs}]\n"
                    f"\t  Training loss: {total_loss / len(dataloader)}\n"
                    f"\t  Reconstruction loss: {total_rec_loss / len(dataloader)}\n"
                    f"\t  Quantization loss: {total_quant_loss / len(dataloader)}\n")
        self.log("[TOKENIZER] RQ-VAE training complete.")

        # Save model
        torch.save(rqvae_model.state_dict(), model_path, pickle_protocol=4)
        return rqvae_model

    def _extract_rqvae_centroids(self, rqvae_model: RQVAE) -> np.ndarray:
        """
        Extract centroids from trained RQ-VAE model.

        Args:
            rqvae_model (RQVAE): Trained RQ-VAE model.

        Returns:
            np.ndarray: Centroids with shape (M, K, D) where M is number of codebooks,
                       K is codebook size, and D is latent dimension.
        """
        centroids_list = []
        for layer in rqvae_model.rq.vq_layers:
            centroid = layer.embedding.weight.detach().cpu().numpy()
            centroids_list.append(centroid)

        centroids = np.stack(centroids_list, axis=0)
        self.log(f'[TOKENIZER] Extracted RQ-VAE centroids with shape: {centroids.shape}')
        return centroids

    def _generate_semantic_id_rqvae(
        self,
        sent_embs: np.ndarray,
        sem_ids_path: str,
        train_mask: np.ndarray
    ) -> None:
        """
        Generates semantic IDs using RQ-VAE (Residual Quantized VAE) with
        conflict resolution to ensure uniqueness.
        Unlike approaches that add extra digits to resolve conflicts, PACE reassigns
        conflicting items to nearby semantic IDs based on centroid distances.

        Args:
            sent_embs (np.ndarray): The sentence embeddings.
            sem_ids_path (str): The path to save the semantic IDs.
            train_mask (np.ndarray): A boolean mask indicating which items are used for training.

        Returns:
            None
        """
        device = self.config['device']
        
        # Prepare training embeddings
        embs_for_training = torch.FloatTensor(sent_embs[train_mask]).to(device)
        all_sent_embs = torch.FloatTensor(sent_embs).to(device)
        
        # Train or load RQ-VAE model
        model_dir = os.path.dirname(sem_ids_path)
        model_path = os.path.join(model_dir, 'rqvae_model.pth')
        rqvae_model = self._train_rqvae(embs_for_training, model_path)
        
        # Extract centroids for conflict resolution
        rqvae_centroids = self._extract_rqvae_centroids(rqvae_model)
        
        # Generate semantic IDs using the trained model
        rqvae_model.eval()
        with torch.no_grad():
            rqvae_sem_ids = rqvae_model.get_indices(all_sent_embs, use_sk=False).cpu().numpy()
        
        # Convert to item -> semantic ID dict (without extending with extra digit)
        item2sem_ids = {}
        for i in range(rqvae_sem_ids.shape[0]):
            item = self.id2item[i + 1]
            item2sem_ids[item] = tuple(rqvae_sem_ids[i].tolist())
        
        # Resolve conflicts using reassignment to nearby semantic IDs
        self.log("[TOKENIZER] Resolving conflicts for rqvae using conflict resolution...")
        conflict_free_item2sem_ids = self._resolve_conflicts(item2sem_ids, rqvae_centroids)
        
        # Save result
        self.log(f'[TOKENIZER] Saving semantic IDs to {sem_ids_path}...')
        with open(sem_ids_path, 'w') as f:
            json.dump(conflict_free_item2sem_ids, f)

    def _permute_semantic_ids(self, item2sem_ids: dict) -> dict:
        """
        Permute semantic IDs according to the configured permutation index.
        For n_digit tokens, there are n_digit! possible permutations.
        
        Args:
            item2sem_ids (dict): A dictionary mapping items to their semantic IDs (tuples).
        
        Returns:
            dict: A dictionary with permuted semantic IDs.
        """
        perm_index = self.config.get('vq_permutation', 0)

        if perm_index == 0:
            self.log('[TOKENIZER] No permutation applied (vq_permutation=0).')
            return item2sem_ids

        # Generate all possible permutations for indices [0, 1, ..., n_digit-1]
        all_perms = list(permutations(range(self.n_digit)))

        if perm_index < 0 or perm_index >= len(all_perms):
            raise ValueError(
                f'Invalid vq_permutation={perm_index}. '
                f'For n_digit={self.n_digit}, valid range is 0-{len(all_perms)-1}.'
            )

        perm_order = all_perms[perm_index]
        self.log(f'[TOKENIZER] Applying permutation {perm_index}: {perm_order}')

        # Apply permutation to all semantic IDs
        permuted_item2sem_ids = {}
        for item, sem_id in item2sem_ids.items():
            sem_id_list = list(sem_id)
            permuted_sem_id = tuple(sem_id_list[i] for i in perm_order)
            permuted_item2sem_ids[item] = permuted_sem_id

        return permuted_item2sem_ids

    def _sem_ids_to_tokens(self, item2sem_ids: dict) -> dict:
        """
        Converts semantic IDs to tokens.

        Args:
            item2sem_ids (dict): A dictionary mapping items to their corresponding semantic IDs.

        Returns:
            dict: A dictionary mapping items to their corresponding tokens.
        """
        sem_id_offsets = [0]
        for digit in range(1, self.n_digit):
            sem_id_offsets.append(sem_id_offsets[-1] + self.codebook_sizes[digit - 1])
        for item in item2sem_ids:
            tokens = list(item2sem_ids[item])
            for digit in range(self.n_digit):
                # "+ 1" as 0 is reserved for padding
                tokens[digit] += sem_id_offsets[digit] + 1
            item2sem_ids[item] = tuple(tokens)
        return item2sem_ids

    def _init_tokenizer(self, dataset: SequenceDataset):
        """
        Initialize the tokenizer.

        Args:
            dataset (SequenceDataset): The dataset object.

        Returns:
            dict: A dictionary mapping items to semantic IDs.
        """
        # Load semantic IDs
        vq_method = self.config.get('vq_method', 'opq')
        vq_setting = f'{self.config["vq_n_codebooks"]}x{self.config["vq_codebook_size"]}'
        public_cache_suffix = ''
        sem_ids_path = os.path.join(
            dataset.cache_dir, 'processed',
            f'{os.path.basename(self.config["sent_emb_model"])}_{vq_method}_{vq_setting}{public_cache_suffix}.sem_ids'
        )
        legacy_public_sem_ids_path = os.path.join(
            dataset.cache_dir, 'processed',
            f'{os.path.basename(self.config["sent_emb_model"])}_{vq_method}_{vq_setting}_psid.sem_ids'
        )
        legacy_sem_ids_path = os.path.join(
            dataset.cache_dir, 'processed',
            f'{os.path.basename(self.config["sent_emb_model"])}_{vq_method}_{vq_setting}_dedup.sem_ids'
        )
        load_sem_ids_path = sem_ids_path
        if not os.path.exists(load_sem_ids_path):
            if os.path.exists(legacy_public_sem_ids_path):
                load_sem_ids_path = legacy_public_sem_ids_path
                self.log(
                    f'[TOKENIZER] Loading legacy semantic IDs from {legacy_public_sem_ids_path}...',
                    level='warning',
                )
            elif os.path.exists(legacy_sem_ids_path):
                load_sem_ids_path = legacy_sem_ids_path
                self.log(
                    f'[TOKENIZER] Loading legacy semantic IDs from {legacy_sem_ids_path}...',
                    level='warning',
                )

        if not os.path.exists(load_sem_ids_path):
            # Load or encode sentence embeddings
            sent_emb_path = os.path.join(
                dataset.cache_dir, 'processed',
                f'{os.path.basename(self.config["sent_emb_model"])}.sent_emb'
            )
            if os.path.exists(sent_emb_path):
                self.log(f'[TOKENIZER] Loading sentence embeddings from {sent_emb_path}...')
                sent_embs = np.fromfile(sent_emb_path, dtype=np.float32).reshape(-1, self.config['sent_emb_dim'])
            else:
                self.log(f'[TOKENIZER] Encoding sentence embeddings...')
                sent_embs = self._encode_sent_emb(dataset, sent_emb_path)
            # PCA
            if self.config['sent_emb_pca'] > 0:
                self.log(f'[TOKENIZER] Applying PCA to sentence embeddings...')
                from sklearn.decomposition import PCA
                pca = PCA(n_components=self.config['sent_emb_pca'], whiten=True)
                sent_embs = pca.fit_transform(sent_embs)
            self.log(f'[TOKENIZER] Sentence embeddings shape: {sent_embs.shape}')

            # Generate semantic IDs
            training_item_mask = self._get_items_for_training(dataset)
            if vq_method == 'opq':
                self.log(f'[TOKENIZER] Semantic IDs not found. Training index using Faiss OPQ...')
                self._generate_semantic_id_opq(sent_embs, sem_ids_path, training_item_mask)
            elif vq_method == 'rqkmeans':
                self.log(f'[TOKENIZER] Semantic IDs not found. Training index using RQ K-means (Faiss)...')
                self._generate_semantic_id_rqkmeans(sent_embs, sem_ids_path, training_item_mask)
            elif vq_method == 'rqvae':
                self.log(f'[TOKENIZER] Semantic IDs not found. Training RQ-VAE model...')
                self._generate_semantic_id_rqvae(sent_embs, sem_ids_path, training_item_mask)
            else:
                raise ValueError(f'Unknown vq_method: {vq_method}. Supported methods: opq, rqkmeans, rqvae')
            load_sem_ids_path = sem_ids_path

        self.log(f'[TOKENIZER] Loading semantic IDs from {load_sem_ids_path}...')
        item2sem_ids = json.load(open(load_sem_ids_path, 'r'))
        item2sem_ids = self._permute_semantic_ids(item2sem_ids)
        item2tokens = self._sem_ids_to_tokens(item2sem_ids)

        return item2tokens

    @property
    def n_digit(self):
        """
        Returns the number of digits for the tokenizer.

        The number of digits is determined by the value of `vq_n_codebooks` in the configuration.
        """
        return self.config['vq_n_codebooks']

    @property
    def codebook_sizes(self):
        """
        Returns the codebook size for the PACE tokenizer.

        If `vq_codebook_size` is a list, it returns the list as is.
        If `vq_codebook_size` is an integer, it returns a list with `n_digit` elements,
        where each element is equal to `vq_codebook_size`.

        Returns:
            list: The codebook size for the PACE tokenizer.
        """
        if isinstance(self.config['vq_codebook_size'], list):
            return self.config['vq_codebook_size']
        else:
            return [self.config['vq_codebook_size']] * self.n_digit

    def _token_single_user(self, user: str) -> int:
        """
        Tokenizes a single user.

        Args:
            user (str): The user to tokenize.

        Returns:
            int: The tokenized user ID.

        """
        user_id = self.user2id[user]
        return self.base_user_token + user_id % self.n_user_tokens

    def _token_single_item(self, item: str) -> int:
        """
        Tokenizes a single item.

        Args:
            item (str): The item to be tokenized.

        Returns:
            list: The tokens corresponding to the item.
        """
        return self.item2tokens[item]

    def _get_summary_tokens(self) -> list[int]:
        """Returns the fixed summary token IDs for prompt-style input augmentation."""
        if self.n_summary_tokens == 0:
            return []
        return list(range(self.base_summary_token, self.base_summary_token + self.n_summary_tokens))

    def _encode_route_slot_tokens(
        self,
        ranked_c1_tokens: list[int],
        slot_offset: int,
        n_slots: int,
    ) -> list[int]:
        route_tokens = []
        for local_slot_idx in range(n_slots):
            global_slot_idx = slot_offset + local_slot_idx
            slot_base = self.base_route_anchor_token + global_slot_idx * self.route_anchor_bucket_size
            if local_slot_idx < len(ranked_c1_tokens):
                route_tokens.append(slot_base + ranked_c1_tokens[local_slot_idx])
            else:
                route_tokens.append(slot_base)
        return route_tokens

    def _rank_seen_route_c1_tokens(self, history_items: list[str]) -> list[int]:
        if not history_items:
            return []

        c1_count = defaultdict(int)
        c1_recent_count = defaultdict(int)
        c1_last_gap = {}
        c1_first_occurrence = {}
        recent_start = max(0, len(history_items) - self.seen_route_recent_window)

        for idx, item in enumerate(history_items):
            c1_token = self._token_single_item(item)[0]
            c1_count[c1_token] += 1
            if idx >= recent_start:
                c1_recent_count[c1_token] += 1
            c1_last_gap[c1_token] = len(history_items) - 1 - idx
            c1_first_occurrence.setdefault(c1_token, idx)

        if self.seen_route_source == 'c1_count':
            return sorted(
                c1_count.keys(),
                key=lambda token: (c1_count[token], -c1_first_occurrence[token]),
                reverse=True,
            )

        return sorted(
            c1_count.keys(),
            key=lambda token: (
                c1_recent_count[token],
                c1_count[token],
                -c1_last_gap[token],
                -c1_first_occurrence[token],
            ),
            reverse=True,
        )

    def _build_fallback_route_tables(self, dataset: SequenceDataset) -> None:
        global_next_c1_counts = defaultdict(int)
        next_c1_from_c2 = defaultdict(lambda: defaultdict(int))
        all_c1_tokens = set()

        for tokens in self.item2tokens.values():
            all_c1_tokens.add(tokens[0])

        # The fallback route is a training-only empirical prior over next c1 prefixes
        # conditioned on the last observed (c1, c2) state.
        train_split = dataset.split_data if dataset.split_data is not None else dataset.split()
        train_item_seqs = train_split['train']['item_seq']
        if hasattr(train_item_seqs, 'tolist'):
            train_item_seqs = train_item_seqs.tolist()

        for item_seq in train_item_seqs:
            token_seq = [
                self.item2tokens[item]
                for item in item_seq
                if item in self.item2tokens
            ]
            for idx in range(1, len(token_seq)):
                prev_c2 = tuple(token_seq[idx - 1][:2])
                next_c1 = token_seq[idx][0]
                global_next_c1_counts[next_c1] += 1
                next_c1_from_c2[prev_c2][next_c1] += 1

        ranked_global_c1_tokens = sorted(
            all_c1_tokens,
            key=lambda token: (global_next_c1_counts[token], -token),
            reverse=True,
        )
        ranked_next_c1_by_c2 = {}
        for prev_c2, next_counts in next_c1_from_c2.items():
            ranked_next_c1_by_c2[prev_c2] = sorted(
                all_c1_tokens,
                key=lambda token: (
                    next_counts.get(token, 0),
                    global_next_c1_counts[token],
                    -token,
                ),
                reverse=True,
            )

        self.global_next_c1_counts = dict(global_next_c1_counts)
        self.global_total_next_c1 = max(1, sum(global_next_c1_counts.values()))
        self.global_ranked_c1_tokens = ranked_global_c1_tokens
        self.fallback_ranked_c1_by_c2 = ranked_next_c1_by_c2
        self.fallback_next_c1_counts = {
            prev_c2: dict(next_counts)
            for prev_c2, next_counts in next_c1_from_c2.items()
        }
        self.fallback_total_by_c2 = {
            prev_c2: sum(next_counts.values())
            for prev_c2, next_counts in next_c1_from_c2.items()
        }

    def _rank_fallback_route_c1_tokens(self, history_items: list[str]) -> list[int]:
        if not self.global_ranked_c1_tokens:
            return []
        if not history_items:
            return list(self.global_ranked_c1_tokens)

        if self.fallback_route_source == 'last_c2_transition':
            last_history_tokens = self._token_single_item(history_items[-1])
            last_c2 = tuple(last_history_tokens[:2])
            return list(
                self.fallback_ranked_c1_by_c2.get(
                    last_c2,
                    self.global_ranked_c1_tokens,
                )
            )

        return list(self.global_ranked_c1_tokens)

    def _get_seen_route_anchor_tokens(self, history_items: list[str]) -> list[int]:
        if self.n_seen_route_tokens == 0:
            return []
        ranked_c1_tokens = self._rank_seen_route_c1_tokens(history_items)
        return self._encode_route_slot_tokens(
            ranked_c1_tokens[:self.n_seen_route_tokens],
            slot_offset=0,
            n_slots=self.n_seen_route_tokens,
        )

    def _get_fallback_route_anchor_tokens(self, history_items: list[str]) -> list[int]:
        if self.n_fallback_route_tokens == 0:
            return []
        ranked_c1_tokens = self._rank_fallback_route_c1_tokens(history_items)
        return self._encode_route_slot_tokens(
            ranked_c1_tokens[:self.n_fallback_route_tokens],
            slot_offset=self.n_seen_route_tokens,
            n_slots=self.n_fallback_route_tokens,
        )

    def _get_route_anchor_tokens(self, history_items: list[str]) -> list[int]:
        route_anchor_tokens = []
        route_anchor_tokens.extend(self._get_seen_route_anchor_tokens(history_items))
        route_anchor_tokens.extend(self._get_fallback_route_anchor_tokens(history_items))
        return route_anchor_tokens

    def _get_seen_route_stats(self, history_items: list[str]) -> tuple[int | None, list[float], int]:
        if not history_items:
            return None, [0.0] * 5, 0

        # The seen route summarizes the user's own c1 history with recency- and frequency-aware
        # statistics before the generator learns how much to trust it.
        c1_count = defaultdict(int)
        c1_recent_count = defaultdict(int)
        c1_last_gap = {}
        recent_start = max(0, len(history_items) - self.seen_route_recent_window)
        for idx, item in enumerate(history_items):
            c1_token = self._token_single_item(item)[0]
            c1_count[c1_token] += 1
            if idx >= recent_start:
                c1_recent_count[c1_token] += 1
            c1_last_gap[c1_token] = len(history_items) - 1 - idx

        ranked_c1_tokens = self._rank_seen_route_c1_tokens(history_items)
        if not ranked_c1_tokens:
            return None, [0.0] * 5, 0

        seen_c1 = ranked_c1_tokens[0]
        count_all = float(c1_count[seen_c1])
        count_recent = float(c1_recent_count[seen_c1])
        last_gap = float(c1_last_gap[seen_c1])
        local_window = float(max(1, min(len(history_items), self.seen_route_recent_window)))
        local_density = count_recent / local_window
        history_confidence = count_all / float(max(1, len(history_items)))
        recency_score = 1.0 / (1.0 + last_gap)
        stats = [
            count_all,
            count_recent,
            recency_score,
            local_density,
            history_confidence,
        ]
        return seen_c1, stats, 1

    def _get_fallback_route_stats(
        self,
        history_items: list[str],
        seen_c1: int | None = None,
    ) -> tuple[int | None, list[float], int]:
        # The fallback route backs off to transition counts collected from the training split and
        # remains tied to the last local (c1, c2) prefix state when history is available.
        ranked_c1_tokens = self._rank_fallback_route_c1_tokens(history_items)
        if not ranked_c1_tokens:
            return None, [0.0] * 5, 0

        fallback_c1 = ranked_c1_tokens[0]
        if history_items:
            last_history_tokens = self._token_single_item(history_items[-1])
            last_c2 = tuple(last_history_tokens[:2])
            next_counts = self.fallback_next_c1_counts.get(last_c2, {})
            total_count = float(self.fallback_total_by_c2.get(last_c2, 0))
            has_transition_table = 1.0 if total_count > 0 else 0.0
        else:
            next_counts = {}
            total_count = 0.0
            has_transition_table = 0.0

        transition_count = float(next_counts.get(fallback_c1, 0))
        transition_prob = transition_count / total_count if total_count > 0 else 0.0
        global_count = float(self.global_next_c1_counts.get(fallback_c1, 0))
        global_prob = global_count / float(self.global_total_next_c1)
        same_as_seen = 1.0 if seen_c1 is not None and fallback_c1 == seen_c1 else 0.0
        stats = [
            transition_count,
            transition_prob,
            global_prob,
            has_transition_table,
            same_as_seen,
        ]
        return fallback_c1, stats, 1

    def _compute_same_c1_sampling_features(
        self,
        target_c1: int,
        seen_c1: int | None,
        fallback_c1: int | None,
        seen_route_valid: int,
        fallback_route_valid: int,
    ) -> dict:
        seen_match = int(
            seen_route_valid and seen_c1 is not None and target_c1 == int(seen_c1)
        )
        fallback_match = int(
            fallback_route_valid and fallback_c1 is not None and target_c1 == int(fallback_c1)
        )
        match_count = seen_match + fallback_match
        return {
            'target_c1': int(target_c1),
            'same_c1_match_seen': seen_match,
            'same_c1_match_fallback': fallback_match,
            'same_c1_any_match': int(match_count > 0),
            'same_c1_dual_match': int(match_count > 1),
        }

    def _build_prompt_role_masks(
        self,
        summary_positions: list[int],
        seen_positions: list[int],
        fallback_positions: list[int],
    ) -> tuple[list[int], list[int], list[int]]:
        summary_mask = [0] * self.max_token_seq_len
        seen_mask = [0] * self.max_token_seq_len
        fallback_mask = [0] * self.max_token_seq_len
        for pos in summary_positions:
            if 0 <= pos < self.max_token_seq_len:
                summary_mask[pos] = 1
        for pos in seen_positions:
            if 0 <= pos < self.max_token_seq_len:
                seen_mask[pos] = 1
        for pos in fallback_positions:
            if 0 <= pos < self.max_token_seq_len:
                fallback_mask[pos] = 1
        return summary_mask, seen_mask, fallback_mask

    def _tokenize_once(self, example: dict) -> tuple:
        """
        Tokenizes a single example.

        Args:
            example (dict): A dictionary containing the example data.

        Returns:
            tuple: A tuple containing the tokenized input_ids, attention_mask, and labels.
        """
        max_item_seq_len = self.config['max_item_seq_len']

        # input_ids
        user_token = self._token_single_user(example['user'])
        history_items = example['item_seq'][:-1][-max_item_seq_len:]
        history_tokens = []
        for item in history_items:
            history_tokens.extend(self._token_single_item(item))
        # Summary tokens and route-anchor tokens expose the two DRCP coarse hypotheses directly to
        # the generator, while the auxiliary statistics below support route aggregation and AAPR.
        summary_tokens = self._get_summary_tokens()
        route_anchor_tokens = self._get_route_anchor_tokens(history_items)
        seen_anchor_tokens = route_anchor_tokens[:self.n_seen_route_tokens]
        fallback_anchor_tokens = route_anchor_tokens[
            self.n_seen_route_tokens:self.n_seen_route_tokens + self.n_fallback_route_tokens
        ]
        seen_c1, seen_route_stats, seen_route_valid = self._get_seen_route_stats(history_items)
        fallback_c1, fallback_route_stats, fallback_route_valid = self._get_fallback_route_stats(
            history_items,
            seen_c1=seen_c1,
        )
        target_item_tokens = list(self._token_single_item(example['item_seq'][-1]))
        target_c1 = int(target_item_tokens[0]) if target_item_tokens else -1
        same_c1_sampling_features = self._compute_same_c1_sampling_features(
            target_c1=target_c1,
            seen_c1=seen_c1,
            fallback_c1=fallback_c1,
            seen_route_valid=seen_route_valid,
            fallback_route_valid=fallback_route_valid,
        )

        input_ids = [user_token]
        summary_positions = []
        seen_route_positions = []
        fallback_route_positions = []
        if self.summary_token_position == 'head':
            summary_positions.extend(range(len(input_ids), len(input_ids) + len(summary_tokens)))
            input_ids.extend(summary_tokens)
        if self.route_anchor_position == 'head':
            seen_route_positions.extend(range(len(input_ids), len(input_ids) + len(seen_anchor_tokens)))
            input_ids.extend(seen_anchor_tokens)
            fallback_route_positions.extend(range(len(input_ids), len(input_ids) + len(fallback_anchor_tokens)))
            input_ids.extend(fallback_anchor_tokens)
        if self.summary_token_position == 'head':
            input_ids.extend(history_tokens)
        else:
            input_ids.extend(history_tokens)
        if self.summary_token_position == 'tail':
            summary_positions.extend(range(len(input_ids), len(input_ids) + len(summary_tokens)))
            input_ids.extend(summary_tokens)
        if self.route_anchor_position == 'tail':
            seen_route_positions.extend(range(len(input_ids), len(input_ids) + len(seen_anchor_tokens)))
            input_ids.extend(seen_anchor_tokens)
            fallback_route_positions.extend(range(len(input_ids), len(input_ids) + len(fallback_anchor_tokens)))
            input_ids.extend(fallback_anchor_tokens)
        input_ids.append(self.eos_token)
        input_ids.extend([self.padding_token] * (self.max_token_seq_len - len(input_ids)))

        # attention_mask
        item_seq_len = len(history_items)
        attention_mask = [
            1
        ] * (
            self.n_digit * item_seq_len + self.n_summary_tokens +
            self.n_route_anchor_tokens + 2
        )
        attention_mask.extend([0] * (self.max_token_seq_len - len(attention_mask)))

        # labels
        labels = target_item_tokens + [self.eos_token]
        summary_mask, seen_route_mask, fallback_route_mask = self._build_prompt_role_masks(
            summary_positions,
            seen_route_positions,
            fallback_route_positions,
        )
        extras = {
            'summary_mask': summary_mask,
            'seen_route_mask': seen_route_mask,
            'fallback_route_mask': fallback_route_mask,
            'seen_route_stats': seen_route_stats,
            'fallback_route_stats': fallback_route_stats,
            'seen_route_valid': seen_route_valid,
            'fallback_route_valid': fallback_route_valid,
            'seen_route_c1': -1 if seen_c1 is None else int(seen_c1),
            'fallback_route_c1': -1 if fallback_c1 is None else int(fallback_c1),
            'target_c1': same_c1_sampling_features['target_c1'],
            'same_c1_match_seen': same_c1_sampling_features['same_c1_match_seen'],
            'same_c1_match_fallback': same_c1_sampling_features['same_c1_match_fallback'],
            'same_c1_any_match': same_c1_sampling_features['same_c1_any_match'],
            'same_c1_dual_match': same_c1_sampling_features['same_c1_dual_match'],
        }

        return input_ids, attention_mask, labels, extras

    def tokenize_function(self, example: dict, split: str) -> dict:
        """
        Tokenizes the input example based on the specified split.

        Args:
            example (dict): The input example containing user and item sequence.
            split (str): The split type, either 'train' or any other value.

        Returns:
            dict: A dictionary containing the tokenized input, attention mask, and labels.
                - If split is 'train', returns:
                    {
                        'input_ids': List[List[int]],
                        'attention_mask': List[List[int]],
                        'labels': List[List[int]]
                    }
                - If split is not 'train', returns:
                    {
                        'input_ids': List[int],
                        'attention_mask': List[int],
                        'labels': List[int]
                    }
        """
        if split == 'train':
            n_return_examples = len(example['item_seq'][0]) - 1
            all_input_ids, all_attention_mask, all_labels = [], [], []
            all_summary_mask, all_seen_route_mask, all_fallback_route_mask = [], [], []
            all_seen_route_stats, all_fallback_route_stats = [], []
            all_seen_route_valid, all_fallback_route_valid = [], []
            all_seen_route_c1, all_fallback_route_c1 = [], []
            all_target_c1 = []
            all_same_c1_match_seen, all_same_c1_match_fallback = [], []
            all_same_c1_any_match, all_same_c1_dual_match = [], []
            for i in range(n_return_examples):
                cur_example = {
                    'user': example['user'][0],
                    'item_seq': example['item_seq'][0][:i+2]
                }
                input_ids, attention_mask, labels, extras = self._tokenize_once(cur_example)
                all_input_ids.append(input_ids)
                all_attention_mask.append(attention_mask)
                all_labels.append(labels)
                all_summary_mask.append(extras['summary_mask'])
                all_seen_route_mask.append(extras['seen_route_mask'])
                all_fallback_route_mask.append(extras['fallback_route_mask'])
                all_seen_route_stats.append(extras['seen_route_stats'])
                all_fallback_route_stats.append(extras['fallback_route_stats'])
                all_seen_route_valid.append(extras['seen_route_valid'])
                all_fallback_route_valid.append(extras['fallback_route_valid'])
                all_seen_route_c1.append(extras['seen_route_c1'])
                all_fallback_route_c1.append(extras['fallback_route_c1'])
                all_target_c1.append(extras['target_c1'])
                all_same_c1_match_seen.append(extras['same_c1_match_seen'])
                all_same_c1_match_fallback.append(extras['same_c1_match_fallback'])
                all_same_c1_any_match.append(extras['same_c1_any_match'])
                all_same_c1_dual_match.append(extras['same_c1_dual_match'])
            return {
                'input_ids': all_input_ids,
                'attention_mask': all_attention_mask,
                'labels': all_labels,
                'summary_mask': all_summary_mask,
                'seen_route_mask': all_seen_route_mask,
                'fallback_route_mask': all_fallback_route_mask,
                'seen_route_stats': all_seen_route_stats,
                'fallback_route_stats': all_fallback_route_stats,
                'seen_route_valid': all_seen_route_valid,
                'fallback_route_valid': all_fallback_route_valid,
                'seen_route_c1': all_seen_route_c1,
                'fallback_route_c1': all_fallback_route_c1,
                'target_c1': all_target_c1,
                'same_c1_match_seen': all_same_c1_match_seen,
                'same_c1_match_fallback': all_same_c1_match_fallback,
                'same_c1_any_match': all_same_c1_any_match,
                'same_c1_dual_match': all_same_c1_dual_match,
            }
        else:
            input_ids, attention_mask, labels, extras = self._tokenize_once({k: v[0] for k, v in example.items()})
            return {
                'input_ids': [input_ids],
                'attention_mask': [attention_mask],
                'labels': [labels],
                'summary_mask': [extras['summary_mask']],
                'seen_route_mask': [extras['seen_route_mask']],
                'fallback_route_mask': [extras['fallback_route_mask']],
                'seen_route_stats': [extras['seen_route_stats']],
                'fallback_route_stats': [extras['fallback_route_stats']],
                'seen_route_valid': [extras['seen_route_valid']],
                'fallback_route_valid': [extras['fallback_route_valid']],
                'seen_route_c1': [extras['seen_route_c1']],
                'fallback_route_c1': [extras['fallback_route_c1']],
                'target_c1': [extras['target_c1']],
                'same_c1_match_seen': [extras['same_c1_match_seen']],
                'same_c1_match_fallback': [extras['same_c1_match_fallback']],
                'same_c1_any_match': [extras['same_c1_any_match']],
                'same_c1_dual_match': [extras['same_c1_dual_match']],
            }

    def tokenize(self, datasets: dict) -> dict:
        """
        Tokenizes the given datasets.

        Args:
            datasets (dict): A dictionary of datasets to tokenize.

        Returns:
            dict: A dictionary of tokenized datasets.
        """
        tokenized_datasets = {}
        for split in datasets:
            tokenized_datasets[split] = datasets[split].map(
                lambda t: self.tokenize_function(t, split),
                batched=True,
                batch_size=1,
                remove_columns=datasets[split].column_names,
                num_proc=self.config['num_proc'],
                desc=f'Tokenizing {split} set: '
            )

        for split in datasets:
            tokenized_datasets[split].set_format(type='torch')

        return tokenized_datasets

    @property
    def vocab_size(self) -> int:
        """
        Returns the vocabulary size for the PACE tokenizer.
        """
        return self.eos_token + 1

    @property
    def max_token_seq_len(self) -> int:
        """
        Returns the maximum token sequence length for the PACE tokenizer.
        """
        # +2 for user token and eos token, plus optional prompt tokens.
        return self.config['max_item_seq_len'] * self.n_digit + \
            self.n_summary_tokens + self.n_route_anchor_tokens + 2

    def _get_codebook_bits(self, n_codebook):
        x = math.log2(n_codebook)
        assert x.is_integer() and x >= 0, "Invalid value for n_codebook"
        return int(x)
