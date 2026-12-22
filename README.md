# Early Representation Drift and Out-of-Distribution Robustness

**Georgia Tech Deep Learning Research**

[Read the full report (PDF)](report.pdf)

**Authors:** Isabella Han, Mehmed Emre Aktas, and Astin Teferi.

We investigated whether changes measured early during CLIP ViT-B/16 fine-tuning predict robustness under distribution shift. The team ran 30 experiments spanning full fine-tuning, linear probing, LP-FT, and L2-SP, using three random seeds and three OOD benchmarks.

## Isabella Han's contributions

- Implemented linear CKA, encoder weight displacement, and feature cosine distance in PyTorch, with unit tests.
- Implemented STL-10 class alignment and inspected CLIP transformer modules.
- Implemented full fine-tuning and linear probing; integrated all four training regimes and drift measurements at 5%, 10%, and 20% of training into the main loop.
- Executed the ten seed-2 training configurations and corresponding OOD evaluations on Georgia Tech's PACE-ICE cluster.
- Collaborated on verifying outputs and writing the final report. The report includes the full team contribution breakdown.

## Main findings

At 20% of training, encoder weight displacement correlated with STL-10 effective robustness at Spearman rho = -0.861; CKA distance reached -0.717. Simpler weight displacement generalized better across held-out training regimes. A held-out early-warning rule identified nine of twelve fragile runs without flagging a robust run in this experiment. These are team findings.

The relationship reversed on synthetic corruptions. The study covers one vision backbone, one training dataset, and nine independent hyperparameter configurations. Drift and learning rate remain partly confounded, and the early-warning rule requires OOD data for calibration.

## Project context

This research was completed as a Georgia Tech deep learning course project. The report is not a peer-reviewed publication. This repository hosts the report and contribution summary; the original team code is on Georgia Tech's GitHub Enterprise instance and may require institutional access. Public source code is not included here.
