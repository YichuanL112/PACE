# PACE

This repository provides the code for PACE described in our AAAI'27 paper "Prefix-Aware Coarse-to-Fine Enhancements for Generative Recommendation".

Generative recommenders with hierarchical semantic IDs often assume that a better (lower-collision) codebook leads to better recommendations. We find that, under a lightweight generator, collision statistics alone do not determine top-k quality. PACE is a generator-side framework: **Dual-Route Coarse Prompting (DRCP)** exposes a history-grounded and a transition-backed coarse-route hypothesis to the encoder, and **Ambiguity-Aware Prefix Refinement (AAPR)** applies a bounded, route-conditioned correction at the `c1 -> c2` decoding step. The code implementation preserves the core innovation of the work; other complete details will be added later.

## Citing this work

```bibtex
@inproceedings{luo2027pace,
  title={Prefix-Aware Coarse-to-Fine Enhancements for Generative Recommendation},
  author={Yichuan Luo and Ge Gao and Xin Wang and Junyu Li},
  booktitle={{AAAI}},
  year={2027}
}
```

## Acknowledgements

We thank the authors of [Latte](https://github.com/hyp1231/Latte) for releasing their code; our work is greatly inspired by it. The semantic-ID tokenizer in `tokenizer/` is adapted from Latte (MIT License, see `licenses/Latte-MIT.txt`), and the RQ-VAE modules under `tokenizer/models/` follow the implementation released with [LC-Rec](https://github.com/RUCAIBox/LC-Rec).

## License

Code of PACE is CC BY-NC 4.0 licensed, as found in the LICENSE file. Third-party code keeps its original license.
