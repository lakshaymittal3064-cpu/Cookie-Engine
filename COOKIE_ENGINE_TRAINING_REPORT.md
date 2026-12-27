
# Cookie Engine — Phase 4 Development Report

## Release Information

- Engine: Cookie Engine
- Release: v0.12.0
- Teacher engine: v0.11.1
- Phase: 4 — Training Dataset Generation
- Date: December 27, 2026

## 1. Objective

Develop an independent chess training data pipeline
using Cookie Engine's own self-play and search
evaluations.

No external chess engine evaluations are used
as training labels.

## 2. Implemented Features

- Versioned training sample schema
- Diverse opening position generation
- Automated self-play
- Search-based position labelling
- SQLite dataset storage
- Dataset quality validation
- Duplicate position management
- Held-out regression position protection
- Game-based dataset splitting
- SHA-256 dataset verification
- Centralized storage configuration
- Windows-compatible multiprocessing
- Parallel self-play
- Parallel position labelling
- Controlled generation benchmarks
- External hard disk support
- Automated batch generation pipeline
- Completed-stage checkpoint recovery
- Final dataset integrity auditing

## 3. Training Data Pipeline

Opening Generation
    -> Self-Play
    -> Position Extraction
    -> Position Labelling
    -> JSONL Storage
    -> SQLite Database
    -> Dataset Validation
    -> Duplicate Removal
    -> Game-Based Dataset Splitting
    -> Neural Network Training (Phase 5)

## 4. Final Dataset Statistics

| Metric | Result |
|---|---:|
| Production batches | 9 |
| New self-play games scheduled | 180 |
| New accepted labels | 10531 |
| Previous pilot labels | 1365 |
| Combined raw samples | 11896 |
| Records removed | 281 |
| Validated unique samples | 11615 |
| Source games represented | 197 |
| Retention rate | 97.64% |
| External teacher labels | 0 |

The separate external-storage trial dataset
contains 603 accepted labels and is not included
in the production dataset.

## 5. Dataset Splitting

| Dataset | Samples | Games |
|---|---:|---:|
| Training | 8935 | 157 |
| Validation | 1432 | 20 |
| Testing | 1248 | 20 |
| Total | 11615 | 197 |

All splits are separated by source game.

Exact position-key overlap between splits: None.

Split random seed: 42.

## 6. Search Depth Distribution

| Depth | Samples |
|---|---:|
| 2 | 3322 |
| 3 | 5533 |
| 4 | 2057 |
| 5 | 495 |
| 6 | 171 |
| 7 | 28 |
| 8 | 8 |
| 9 | 1 |

Average search depth: 3.03

Median search depth: 3

Depth 3+: 8293 samples (71.40%)

Depth 4+: 2760 samples (23.76%)

## 7. Evaluation Statistics

- Minimum evaluation: -3420 cp
- Maximum evaluation: +3420 cp
- Average evaluation: +3.17 cp
- Median evaluation: +7 cp
- Standard deviation: 856.53 cp
- White to move: 5817 samples
- Black to move: 5798 samples

Evaluations are recorded from the perspective
of the side to move.

## 8. Evaluation Distribution

| Evaluation category | Samples |
|---|---:|
| Strongly losing | 2478 |
| Losing | 1972 |
| Balanced | 2521 |
| Winning | 2135 |
| Strongly winning | 2509 |

## 9. Multiprocessing Benchmark

| Workers | Play/s | Labels/s | Average depth |
|---|---:|---:|---:|
| 1 | 1.812 | 0.734 | 2.85 |
| 2 | 3.577 | 1.654 | 3.00 |
| 4 | 7.167 | 3.310 | 3.01 |
| 8 | 11.449 | 3.667 | 2.63 |

Selected production configuration:

- Self-play workers: 8
- Position labelling workers: 4
- Self-play move time: 500 ms
- Labelling time: 1000 ms
- Minimum accepted search depth: 2
- Maximum self-play plies: 160
- Games per production batch: 20

Four workers provided the highest measured
depth-4+ label throughput.

## 10. Production Performance

- Total execution time: 4243.99 seconds
- New accepted labels: 10531
- Observed combined throughput: 2.48 labels/sec

Original serial throughput: approximately 0.64/sec.

Observed throughput improvement: approximately 3.88x.

The original and production runs used different
games and workloads, so this is not an exact
controlled speedup measurement.

## 11. Hardware and Storage

- CPU: Intel Core i7, 13th generation
- Logical processors: 16
- RAM: 16 GB
- External storage: approximately 1 TB
- Filesystem: NTFS
- External drive: D:

Engine source code remains on the internal SSD.

Large datasets are stored outside the Git repository.

External storage is configurable using the
COOKIE_RESULTS_DIR environment variable.

## 12. Dataset Integrity Results

- SQLite integrity: PASSED
- Dataset checksums: PASSED
- Legal move verification: PASSED
- Sample structure verification: PASSED
- Unique position verification: PASSED
- Sample preservation: PASSED
- Held-out protection: PASSED
- Source game overlap: NONE
- Position key overlap: NONE

Eight tactical regression positions are protected
from inclusion in the training dataset.

## 13. Classical Engine Regression Tests

- Mate-in-one detection: PASSED
- Free queen capture: PASSED
- Poisoned capture avoidance: PASSED
- Stalemate recognition: PASSED

The previously identified Ng5 tactical weakness
remains present at depths 2 through 4.

No new classical engine regression was observed
in the completed tests.

## 14. Current Limitations

- Neural network training has not started.
- Training labels originate from relatively shallow
  classical search evaluations.
- Structural validity does not establish objective
  evaluation accuracy.
- Exact position-key separation does not eliminate
  all similarities between games.
- Completed-stage recovery is supported, but
  individual unfinished searches are not resumed.
- Large-scale validation and splitting currently
  require in-memory processing.
- The dataset is suitable for experimental neural
  training, not sufficient by itself to establish
  competitive engine strength.

## 15. Reproducibility

Production run:

python -m training_data.generation_pipeline --run scale_10k --target 10000 --games-per-batch 20 --play-workers 8 --label-workers 4 --seed 1000 --max-batches 20 --include-pilot

The original pilot files must be available when
using the include-pilot option.

Time-limited searches are not guaranteed to produce
identical labels across repeated generation runs.

Dataset audit:

python -m training_data.dataset_audit

Production dataset completion report:

generation_runs/scale_10k/completed.json (relative to COOKIE_RESULTS_DIR)

The completion report and split manifest identify
the exact generated dataset and its checksums.

## 16. Next Development Phase

Phase 5 — Own Neural Network Development

- PyTorch environment setup
- CUDA and GPU verification
- Chess board tensor encoding
- Neural network architecture
- Training dataset loader
- Loss function and optimizer
- Supervised neural evaluation training
- Validation and overfitting analysis
- Independent test evaluation
- Model checkpoint storage

## Conclusion

Cookie Engine now has an automated and independently
generated training data pipeline.

The project is ready to begin experimental neural
network development using its own chess experience.
