import torch
import torch.nn as nn
from transformers import (
    LogitsProcessor,
    LogitsProcessorList,
    T5Config,
    T5ForConditionalGeneration,
)

from generation.data.sequence_dataset import SequenceDataset
from generation.interfaces import GenerativeRecommender, SequenceTokenizer

# ---------------------------------------------------------------------------
# PACE hardcoded internal hyperparameters
# ---------------------------------------------------------------------------
_HIDDEN_DIM = 128
_MIN_VIS_FACTOR = 0.25


class Step2DigitBiasProcessor(LogitsProcessor):
    """Prefix refinement bias injector used during beam-search decoding."""

    def __init__(self, model, route_state: dict, aux_tensors: dict):
        self.model = model
        self.route_state = {
            key: value.detach()
            for key, value in route_state.items()
            if torch.is_tensor(value)
        }
        self.aux_tensors = {
            key: value.detach()
            for key, value in aux_tensors.items()
            if torch.is_tensor(value)
        }

    def _expand_batch_dict(self, tensor_dict: dict, target_size: int) -> dict:
        if not tensor_dict:
            return {}
        base_size = next(iter(tensor_dict.values())).size(0)
        if base_size == target_size:
            return tensor_dict
        repeat_factor = target_size // base_size
        return {
            key: value.repeat_interleave(repeat_factor, dim=0)
            for key, value in tensor_dict.items()
        }

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if input_ids.shape[1] != 2:
            return scores
        expanded_route_state = self._expand_batch_dict(
            self.route_state, scores.shape[0]
        )
        expanded_aux_tensors = self._expand_batch_dict(
            self.aux_tensors, scores.shape[0]
        )
        bias = self.model._build_refine_c2_bias(
            c1_tokens=input_ids[:, 1],
            route_state=expanded_route_state,
            aux_tensors=expanded_aux_tensors,
        )
        if bias is None:
            return scores
        return scores + bias.to(device=scores.device, dtype=scores.dtype)


class PACE(GenerativeRecommender):
    """
    PACE (Prefix-Aware Coarse-to-fine Enhanced recommendation).

    Three permanently-enabled mechanisms:
    1. Dual-Route Coarse Prompting (DRCP): seen-route + fallback-route tokens
    2. Prefix Refinement: prefix-conditioned c2 logit bias injection
    3. Ambiguity-Aware Training: same-prefix loss reweighting
    """

    def __init__(
        self,
        config: dict,
        dataset: SequenceDataset,
        tokenizer: SequenceTokenizer,
    ):
        super().__init__(config, dataset, tokenizer)

        # ---- T5 backbone -------------------------------------------------
        t5config = T5Config(
            num_layers=config['num_layers'],
            num_decoder_layers=config['num_decoder_layers'],
            d_model=config['d_model'],
            d_ff=config['d_ff'],
            num_heads=config['num_heads'],
            d_kv=config['d_kv'],
            dropout_rate=config['dropout_rate'],
            activation_function=config['activation_function'],
            vocab_size=tokenizer.vocab_size,
            pad_token_id=tokenizer.padding_token,
            eos_token_id=tokenizer.eos_token,
            decoder_start_token_id=0,
            feed_forward_proj=config['feed_forward_proj'],
            n_positions=tokenizer.max_token_seq_len,
        )
        self.t5 = T5ForConditionalGeneration(config=t5config)
        self.d_model = config['d_model']

        # ---- Semantic-code layout ----------------------------------------
        self.digit_token_starts = [1]
        for size in tokenizer.codebook_sizes[:-1]:
            self.digit_token_starts.append(
                self.digit_token_starts[-1] + size
            )
        self.digit2_start = self.digit_token_starts[1]
        self.digit2_size = tokenizer.codebook_sizes[1]
        self.digit2_end = self.digit2_start + self.digit2_size

        # ---- Loss --------------------------------------------------------
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100, reduction='none')
        self.same_c1_loss_match_boost = float(
            config.get('same_c1_loss_match_boost', 1.0)
        )
        self.same_c1_loss_dual_match_boost = float(
            config.get('same_c1_loss_dual_match_boost', 0.5)
        )

        # ---- DRCP: route aggregation (always on) -------------------------
        self.route_dropout_prob = float(
            config.get('route_dropout_prob', 0.10)
        )
        self.max_summary_inject_scale = float(
            config.get('max_summary_inject_scale', 0.35)
        )
        seen_stats_dim = config.get('seen_stats_dim', 5)
        fallback_stats_dim = config.get('fallback_stats_dim', 5)
        self.seen_stats_proj = nn.Sequential(
            nn.Linear(seen_stats_dim, _HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(_HIDDEN_DIM, self.d_model),
        )
        self.fallback_stats_proj = nn.Sequential(
            nn.Linear(fallback_stats_dim, _HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(_HIDDEN_DIM, self.d_model),
        )
        self.route_role_embeddings = nn.Embedding(2, self.d_model)
        self.route_gate = nn.Sequential(  # competitive 3-way gate
            nn.Linear(self.d_model * 3, _HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(_HIDDEN_DIM, 3),
        )
        self.summary_inject_proj = nn.Linear(self.d_model, self.d_model)

        # ---- AAPR: prefix refinement (always on) -------------------------
        self.max_c2_bias_scale = float(
            config.get('max_c2_bias_scale', 0.35)
        )
        self.conflict_suppress_scale = float(
            config.get('conflict_suppress_scale', 0.50)
        )
        # visibility
        self.visibility_summary_scale = float(
            config.get('visibility_summary_scale', 0.50)
        )
        self.visibility_context_scale = float(
            config.get('visibility_context_scale', 0.50)
        )
        self.visibility_role_scale = float(
            config.get('visibility_role_scale', 0.65)
        )
        self.visibility_local_boost = float(
            config.get('visibility_local_boost', 0.35)
        )

        next_extra_numeric_dim = 15  # conflict gate is always on
        next_numeric_dim = seen_stats_dim + fallback_stats_dim + next_extra_numeric_dim
        next_input_dim = self.d_model * 7 + next_numeric_dim + self.d_model  # + c1_embed

        self.activate_gate = nn.Sequential(
            nn.Linear(next_input_dim, _HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(_HIDDEN_DIM, 1),
        )
        self.scale_gate = nn.Sequential(
            nn.Linear(next_input_dim, _HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(_HIDDEN_DIM, 1),
        )
        self.conflict_gate = nn.Sequential(
            nn.Linear(next_input_dim, _HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(_HIDDEN_DIM, 1),
        )
        self.refiner = nn.Sequential(
            nn.Linear(next_input_dim, _HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(_HIDDEN_DIM, self.digit2_size),
        )

        # -- initialisation --
        nn.init.constant_(self.activate_gate[-1].bias, -1.0)
        nn.init.constant_(self.conflict_gate[-1].bias, -1.5)
        nn.init.zeros_(self.refiner[-1].weight)
        nn.init.zeros_(self.refiner[-1].bias)

    # ==================================================================
    # Properties
    # ==================================================================
    @property
    def n_parameters(self) -> str:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb = sum(
            p.numel()
            for p in self.t5.get_input_embeddings().parameters()
            if p.requires_grad
        )
        return (
            f'#Embedding parameters: {emb}\n'
            f'#Non-embedding parameters: {total - emb}\n'
            f'#Total trainable parameters: {total}\n'
        )

    # ==================================================================
    # Helpers
    # ==================================================================
    @staticmethod
    def _masked_average(token_embeds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.float()
        denom = m.sum(dim=1, keepdim=True).clamp_min(1.0)
        return (token_embeds * m.unsqueeze(-1)).sum(dim=1) / denom

    def _extract_aux_tensors(self, batch: dict) -> dict:
        keys = {
            'summary_mask', 'seen_route_mask', 'fallback_route_mask',
            'seen_route_stats', 'fallback_route_stats',
            'seen_route_valid', 'fallback_route_valid',
            'seen_route_c1', 'fallback_route_c1',
        }
        return {k: batch[k] for k in keys if k in batch}

    def _route_keep_mask(self, valid_mask: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.route_dropout_prob <= 0.0:
            return torch.ones_like(valid_mask)
        return torch.bernoulli(
            torch.full_like(valid_mask, 1.0 - self.route_dropout_prob)
        )

    # ==================================================================
    # DRCP: route state & encoder-side injection
    # ==================================================================
    def _compute_route_state(
        self, input_embeds: torch.Tensor, aux_tensors: dict
    ) -> dict:
        if not aux_tensors:
            return {}

        summary_mask = aux_tensors['summary_mask'].float()
        seen_mask = aux_tensors['seen_route_mask'].float()
        fallback_mask = aux_tensors['fallback_route_mask'].float()
        seen_valid = aux_tensors['seen_route_valid'].float().unsqueeze(-1)
        fallback_valid = aux_tensors['fallback_route_valid'].float().unsqueeze(-1)
        seen_stats = aux_tensors['seen_route_stats'].float()
        fallback_stats = aux_tensors['fallback_route_stats'].float()

        # Each route slot combines its token-span evidence with a compact statistics vector.
        summary_repr = self._masked_average(input_embeds, summary_mask)
        seen_repr = self._masked_average(input_embeds, seen_mask)
        fallback_repr = self._masked_average(input_embeds, fallback_mask)

        seen_route_repr = seen_repr + self.seen_stats_proj(seen_stats)
        fallback_route_repr = fallback_repr + self.fallback_stats_proj(fallback_stats)

        # role embeddings
        role_ids = torch.arange(2, device=input_embeds.device)
        role_embeds = self.route_role_embeddings(role_ids)
        seen_route_repr = seen_route_repr + role_embeds[0].unsqueeze(0)
        fallback_route_repr = fallback_route_repr + role_embeds[1].unsqueeze(0)

        # dropout
        seen_valid = seen_valid * self._route_keep_mask(seen_valid)
        fallback_valid = fallback_valid * self._route_keep_mask(fallback_valid)

        # competitive 3-way gate
        gate_input = torch.cat([summary_repr, seen_route_repr, fallback_route_repr], dim=-1)
        gate_logits = self.route_gate(gate_input)
        # Invalid route slots are masked out before arbitration with the summary branch.
        invalid_bias = torch.zeros_like(gate_logits)
        invalid_bias[:, 1] = (seen_valid.squeeze(-1) < 0.5).float() * -1e9
        invalid_bias[:, 2] = (fallback_valid.squeeze(-1) < 0.5).float() * -1e9
        gate_weights = torch.softmax(gate_logits + invalid_bias, dim=-1)
        seen_gate = gate_weights[:, 1:2]
        fallback_gate = gate_weights[:, 2:3]

        seen_context = seen_gate * seen_valid * seen_route_repr
        fallback_context = fallback_gate * fallback_valid * fallback_route_repr

        return {
            'summary_mask': summary_mask,
            'seen_mask': seen_mask,
            'fallback_mask': fallback_mask,
            'summary_repr': summary_repr,
            'seen_route_repr': seen_route_repr,
            'fallback_route_repr': fallback_route_repr,
            'seen_stats': seen_stats,
            'fallback_stats': fallback_stats,
            'seen_valid': seen_valid,
            'fallback_valid': fallback_valid,
            'seen_gate': seen_gate,
            'fallback_gate': fallback_gate,
            'seen_context': seen_context,
            'fallback_context': fallback_context,
            'route_context': seen_context + fallback_context,
        }

    def _apply_route_agg(
        self,
        input_embeds: torch.Tensor,
        aux_tensors: dict,
        route_state: dict | None = None,
    ) -> torch.Tensor:
        if not aux_tensors:
            return input_embeds
        route_state = route_state or self._compute_route_state(input_embeds, aux_tensors)
        updated = input_embeds.clone()

        # DRCP feeds the shared route state back only through the summary-token positions.
        summary_delta = (
            self.max_summary_inject_scale
            * torch.tanh(self.summary_inject_proj(route_state['route_context']))
        )
        updated = updated + route_state['summary_mask'].unsqueeze(-1) * summary_delta.unsqueeze(1)
        return updated

    # ==================================================================
    # AAPR: prefix refinement feature bundle
    # ==================================================================
    def _build_refine_feature_bundle(
        self,
        c1_tokens: torch.Tensor,
        route_state: dict,
        aux_tensors: dict,
    ) -> dict:
        seen_c1 = aux_tensors['seen_route_c1'].long()
        fallback_c1 = aux_tensors['fallback_route_c1'].long()
        seen_valid = route_state['seen_valid']
        fallback_valid = route_state['fallback_valid']
        seen_gate = route_state['seen_gate']
        fallback_gate = route_state['fallback_gate']

        # --- route match signals ---
        same_route = (
            (seen_c1 == fallback_c1)
            & (seen_valid.squeeze(-1) > 0.5)
            & (fallback_valid.squeeze(-1) > 0.5)
        ).float().unsqueeze(-1)
        c1_match_seen = (
            (c1_tokens == seen_c1) & (seen_valid.squeeze(-1) > 0.5)
        ).float().unsqueeze(-1)
        c1_match_fallback = (
            (c1_tokens == fallback_c1) & (fallback_valid.squeeze(-1) > 0.5)
        ).float().unsqueeze(-1)
        any_route_match = torch.maximum(c1_match_seen, c1_match_fallback)

        gate_margin = seen_gate - fallback_gate
        gate_abs_margin = torch.abs(gate_margin)
        dual_route_valid = seen_valid * fallback_valid
        seen_only_valid = seen_valid * (1.0 - fallback_valid)
        single_route_only = torch.clamp(
            seen_valid + fallback_valid - 2.0 * dual_route_valid, min=0.0, max=1.0
        )
        route_disagree = dual_route_valid * (1.0 - same_route)
        route_confidence = torch.maximum(
            seen_gate * seen_valid, fallback_gate * fallback_valid
        )
        agreement_confidence = same_route * 0.5 * (
            seen_gate * seen_valid + fallback_gate * fallback_valid
        )
        fallback_dominant = dual_route_valid * (1.0 - same_route) * (fallback_gate > seen_gate).float()
        seen_dominant = dual_route_valid * (1.0 - same_route) * (seen_gate >= fallback_gate).float()
        ambiguous_route = dual_route_valid * torch.clamp(
            1.0 - gate_abs_margin, min=0.0, max=1.0
        )
        clear_route_score = torch.clamp(
            torch.maximum(
                single_route_only * (0.60 + 0.40 * any_route_match),
                dual_route_valid * torch.maximum(
                    gate_abs_margin,
                    torch.maximum(any_route_match, agreement_confidence),
                ),
            ),
            min=0.0, max=1.0,
        )
        no_explicit_match = (
            (seen_valid * (0.35 + 0.65 * c1_match_seen) * (0.5 + seen_gate)
             + fallback_valid * (0.35 + 0.65 * c1_match_fallback) * (0.5 + fallback_gate))
            < 1e-6
        ).float()

        # --- aligned route context ---
        seen_score = seen_valid * (0.35 + 0.65 * c1_match_seen) * (0.5 + seen_gate)
        fallback_score = fallback_valid * (0.35 + 0.65 * c1_match_fallback) * (0.5 + fallback_gate)
        total_score = seen_score + fallback_score
        # Prefer the route branch that best agrees with the emitted c1; otherwise back off to the
        # shared DRCP route context.
        aligned = (
            seen_score * route_state['seen_route_repr']
            + fallback_score * route_state['fallback_route_repr']
        ) / total_score.clamp_min(1e-6)
        aligned = aligned * (1.0 - no_explicit_match) + route_state['route_context'] * no_explicit_match

        route_delta = route_state['seen_route_repr'] - route_state['fallback_route_repr']
        route_abs_delta = torch.abs(route_delta)

        # Visibility modulation suppresses ambiguous global evidence while preserving local
        # discriminative capacity for the c1 -> c2 correction.
        vis_ambiguity = ambiguous_route * (0.5 + 0.5 * route_disagree)
        summary_vis = torch.clamp(
            1.0 - self.visibility_summary_scale * ambiguous_route,
            min=_MIN_VIS_FACTOR, max=1.0,
        )
        context_vis = torch.clamp(
            1.0 - self.visibility_context_scale * vis_ambiguity,
            min=_MIN_VIS_FACTOR, max=1.0,
        )
        seen_vis = torch.clamp(
            1.0 - self.visibility_role_scale * (
                ambiguous_route * torch.maximum(1.0 - c1_match_seen, fallback_dominant)
            ),
            min=_MIN_VIS_FACTOR, max=1.0,
        )
        fallback_vis = torch.clamp(
            1.0 - self.visibility_role_scale * (
                ambiguous_route * torch.maximum(1.0 - c1_match_fallback, seen_dominant)
            ),
            min=_MIN_VIS_FACTOR, max=1.0,
        )
        local_vis = torch.clamp(
            1.0 + self.visibility_local_boost * vis_ambiguity,
            min=1.0, max=1.0 + self.visibility_local_boost,
        )

        # --- numeric features ---
        numeric = torch.cat([
            route_state['seen_stats'],
            route_state['fallback_stats'],
            seen_valid,
            fallback_valid,
            seen_gate,
            fallback_gate,
            gate_margin,
            gate_abs_margin,
            same_route,
            c1_match_seen,
            c1_match_fallback,
            any_route_match,
            route_confidence,
            agreement_confidence,
            no_explicit_match,
            dual_route_valid,
            route_disagree,
        ], dim=-1)

        # --- modulated representation concatenation ---
        features = torch.cat([
            summary_vis * route_state['summary_repr'],
            seen_vis * route_state['seen_route_repr'],
            fallback_vis * route_state['fallback_route_repr'],
            context_vis * route_state['route_context'],
            context_vis * aligned,
            local_vis * route_delta,
            local_vis * route_abs_delta,
            numeric,
        ], dim=-1)

        # c1 embedding
        c1_embeds = self.t5.get_input_embeddings()(c1_tokens)
        features = torch.cat([features, c1_embeds], dim=-1)

        return {
            'features': features,
            'c1_match_seen': c1_match_seen,
            'c1_match_fallback': c1_match_fallback,
            'any_route_match': any_route_match,
            'dual_route_valid': dual_route_valid,
            'route_disagree': route_disagree,
            'route_confidence': route_confidence,
            'agreement_confidence': agreement_confidence,
            'ambiguous_route': ambiguous_route,
            'clear_route_score': clear_route_score,
            'fallback_dominant': fallback_dominant,
        }

    # ==================================================================
    # AAPR: refine gate computation
    # ==================================================================
    def _compute_refine_stats(self, feature_bundle: dict) -> dict:
        features = feature_bundle['features']

        # activation gate + scale gate → base gate  (Eq. g_i^{base})
        activate_gate = torch.sigmoid(self.activate_gate(features))
        refine_scale = torch.sigmoid(self.scale_gate(features))
        base_gate = activate_gate * (0.25 + 0.75 * refine_scale)

        # confidence prior
        route_prior = torch.clamp(
            0.55 * feature_bundle['route_confidence']
            + 0.25 * feature_bundle['any_route_match']
            + 0.20 * feature_bundle['agreement_confidence'],
            min=0.0, max=1.0,
        )
        refine_gate = base_gate * route_prior

        # conflict suppression
        conflict_gate_val = torch.sigmoid(self.conflict_gate(features))
        conflict_prior = torch.clamp(
            0.40 * feature_bundle['route_disagree']
            + 0.25 * feature_bundle['ambiguous_route']
            + 0.20 * feature_bundle['fallback_dominant']
            + 0.15 * (feature_bundle['dual_route_valid']
                       * (1.0 - feature_bundle['route_confidence'])),
            min=0.0, max=1.0,
        )
        conflict_risk = feature_bundle['dual_route_valid'] * torch.clamp(
            0.5 * conflict_gate_val + 0.5 * conflict_prior,
            min=0.0, max=1.0,
        ) * (1.0 - feature_bundle['clear_route_score'])
        suppress = (
            1.0 - self.conflict_suppress_scale * conflict_risk
        ).clamp_min(0.0)
        refine_gate = refine_gate * suppress

        final_gate = torch.clamp(refine_gate, min=0.0, max=1.0)
        return {'final_gate': final_gate}

    # ==================================================================
    # AAPR: c2 logit bias
    # ==================================================================
    def _build_refine_c2_bias(
        self,
        c1_tokens: torch.Tensor,
        route_state: dict,
        aux_tensors: dict,
    ) -> torch.Tensor | None:
        if not route_state:
            return None

        bundle = self._build_refine_feature_bundle(c1_tokens, route_state, aux_tensors)
        features = bundle['features']
        refine_gate = self._compute_refine_stats(bundle)['final_gate']

        refine_logits = self.refiner(features)
        local_bias = (
            self.max_c2_bias_scale
            * refine_gate
            * torch.tanh(refine_logits)
        )

        # The residual is released only on the c2 token range; all other logits remain untouched.
        full_bias = torch.zeros(
            (features.size(0), self.tokenizer.vocab_size),
            device=features.device, dtype=features.dtype,
        )
        full_bias[:, self.digit2_start:self.digit2_end] = local_bias
        return full_bias

    # ==================================================================
    # Loss  (Eq. w_i)
    # ==================================================================
    def _build_same_c1_loss_weights(
        self, batch: dict, reference: torch.Tensor,
    ) -> torch.Tensor:
        weights = torch.ones_like(reference, dtype=torch.float32)
        if 'same_c1_any_match' not in batch:
            return weights
        # Route-aligned training emphasizes examples whose target c1 agrees with one or both
        # coarse-route hypotheses.
        any_match = batch['same_c1_any_match'].to(reference.device).float()
        weights = weights + self.same_c1_loss_match_boost * any_match
        if 'same_c1_dual_match' in batch:
            dual = batch['same_c1_dual_match'].to(reference.device).float()
            weights = weights + self.same_c1_loss_dual_match_boost * dual
        return weights

    def _compute_adjusted_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        batch: dict | None = None,
    ) -> torch.Tensor:
        token_losses = self.loss_fct(
            logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
        ).reshape(labels.size(0), labels.size(1))
        valid_mask = (labels != -100).float()
        sample_loss = token_losses.sum(dim=1) / valid_mask.sum(dim=1).clamp_min(1.0)
        if batch is None:
            return sample_loss.mean()
        weights = self._build_same_c1_loss_weights(batch, sample_loss)
        return (sample_loss * weights).sum() / weights.sum().clamp_min(1e-6)

    # ==================================================================
    # Encoder inputs
    # ==================================================================
    def _build_encoder_inputs(
        self, batch: dict,
    ) -> tuple[torch.Tensor, torch.Tensor, dict, dict]:
        input_embeds = self.t5.get_input_embeddings()(batch['input_ids'])
        aux = self._extract_aux_tensors(batch)
        route_state = self._compute_route_state(input_embeds, aux)
        input_embeds = self._apply_route_agg(input_embeds, aux, route_state=route_state)
        return input_embeds, batch['attention_mask'], aux, route_state

    # ==================================================================
    # forward / generate
    # ==================================================================
    def forward(self, batch: dict) -> torch.Tensor:
        input_embeds, attn_mask, aux, route_state = self._build_encoder_inputs(batch)
        outputs = self.t5(
            inputs_embeds=input_embeds,
            attention_mask=attn_mask,
            labels=batch['labels'],
        )

        if outputs.logits.size(1) > 1:
            c1_tokens = batch['labels'][:, 0].long()
            c2_bias = self._build_refine_c2_bias(c1_tokens, route_state, aux)
            if c2_bias is not None:
                adjusted = outputs.logits.clone()
                adjusted[:, 1, :] = adjusted[:, 1, :] + c2_bias.to(adjusted.dtype)
                outputs.logits = adjusted

        outputs.loss = self._compute_adjusted_loss(
            outputs.logits, batch['labels'], batch=batch
        )
        return outputs

    def generate(self, batch: dict, n_return_sequences: int = 1) -> torch.Tensor:
        n_digit = self.tokenizer.n_digit
        num_beams = self.config['num_beams']
        batch_size = batch['input_ids'].shape[0]

        with torch.no_grad():
            input_embeds, attn_mask, aux, route_state = self._build_encoder_inputs(batch)
            encoder_outputs = self.t5.encoder(
                inputs_embeds=input_embeds,
                attention_mask=attn_mask,
                return_dict=True,
            )
            logits_processor = LogitsProcessorList([
                Step2DigitBiasProcessor(self, route_state, aux)
            ])
            outputs = self.t5.generate(
                encoder_outputs=encoder_outputs,
                attention_mask=attn_mask,
                max_new_tokens=n_digit + 1,
                num_beams=num_beams,
                num_return_sequences=n_return_sequences,
                return_dict_in_generate=True,
                output_scores=True,
                logits_processor=logits_processor,
                use_cache=True,
            )

        sequences = outputs.sequences
        seq_len = sequences.shape[1]
        sequences = sequences.reshape(batch_size, n_return_sequences, seq_len)
        pred_tokens = sequences[:, :, 1 : 1 + n_digit]
        return pred_tokens
