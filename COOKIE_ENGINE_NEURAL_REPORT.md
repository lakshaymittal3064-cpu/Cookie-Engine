
# Cookie Engine — Phase 5 Neural Network Report

## Release

- Version: v0.13.0
- Model: CookieNet v1
- Teacher: Cookie Engine v0.11.1
- Training method: Supervised learning from own engine evaluations
- External engine training labels: None
- Default evaluator: Classical

## Hardware and Software

- CPU: Intel Core i7 13th Generation
- GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU
- RAM: 16 GB
- Python: 3.14.7
- PyTorch: 2.11.0+cu128
- CUDA runtime: 12.8

## Dataset

| Split | Positions | Source games |
|---|---:|---:|
| Training | 8935 | 157 |
| Validation | 1432 | 20 |
| Test | 1248 | 20 |
| Total | 11615 | 197 |

Splits were separated by source game.
Test positions were excluded from training and model selection.

## Neural Architecture

- Input: 18 x 8 x 8
- Flattened features: 1152
- Hidden layers: 256, 128, 32
- Hidden activation: ReLU
- Output: 1
- Output activation: Tanh
- Trainable parameters: 332225
- Target normalization: tanh(centipawns / 400)
- Raw float32 parameter size: approximately 1.27 MiB

## Training Configuration

- Batch size: 256
- Optimizer: AdamW
- Initial learning rate: 0.001
- Weight decay: 0.0001
- Gradient clipping: 1.0
- Maximum epochs: 100
- Early stopping patience: 15
- Random seed: 42

## Training Experiments

| Metric | Standard | Depth-weighted |
|---|---:|---:|
| Completed epochs | 50 | 44 |
| Best epoch | 35 | 29 |
| Optimizer updates | 1750 | 1540 |
| Training MSE | 0.002990 | 0.005898 |
| Validation MSE | 0.148069 | 0.151002 |
| Validation MAE | 0.263688 | 0.269678 |
| Validation direction accuracy | 89.34% | 87.89% |
| Training duration | 24.33 s | 11.77 s |

Standard CookieNet was selected using validation MSE.

## Independent Test Results

Selected checkpoint: CookieNet v1, epoch 35.

- Test positions: 1248
- Source games: 20
- Neural MSE: 0.218588
- Neural MAE: 0.317754
- Neural RMSE: 0.467533
- Zero baseline MSE: 0.551969
- Material baseline MSE: 0.077565
- Neural direction accuracy: 83.95%
- Material direction accuracy: 91.78%
- Improvement over zero predictor: 60.40%
- Improvement over material: -181.81%

Direction accuracy excludes teacher evaluations within
plus or minus 100 centipawns.

The neural network did not outperform material evaluation.

## Inference Performance

| Benchmark | Positions per second |
|---|---:|
| CPU single forward | 3291.46 |
| CPU single end-to-end | 802.15 |
| GPU single forward | 835.38 |
| GPU single end-to-end | 482.33 |
| CPU batch 256 | 36913.82 |
| GPU batch 256 | 247594.66 |

Batch measurements used pre-encoded positions.
These are evaluation benchmarks, not engine search NPS.

## Selected Model Integrity

SHA-256:

18f1253bec3f928504c7883757e1a7cf6c8e7e8e9489f22d5eb17462d7a3bc9e

## Limitations

- Substantial training-to-validation generalization gap.
- Independent test performance below validation performance.
- Neural prediction error exceeds material evaluation error.
- Limited number of source games and correlated positions.
- Relatively shallow teacher evaluations.
- Single-seed training experiments.
- Single-position neural inference remains expensive.
- No playing strength improvement demonstrated.

## Release Policy

The classical evaluation function remains the default.

The neural network is an experimental model and must not
replace the classical evaluator without controlled testing.

Model files are preserved outside the Git repository.

The model manifest records package checksums and versions.

Exact training reproducibility across different hardware
and software configurations is not guaranteed.

## Future Development

- Efficient CPU neural inference.
- Faster board encoding.
- Configurable hybrid evaluation.
- Material-residual learning experiments.
- Larger and more diverse datasets.
- Improved teacher evaluation quality.
- Controlled classical versus hybrid engine matches.
- Fresh held-out datasets for future model development.
