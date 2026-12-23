# Local NER-aware multilabel classification

Three independent sequence classifiers predict listing type (10 labels), listing status (5), and amenities (152). They receive the original query with predicted `LOCATION` tokens removed. The local DistilBERT NER checkpoint is a separate dependency; its original training notebook is in the sibling token-classifier project.

## Setup

Use a Python environment with PyTorch, Transformers, spaCy, NumPy and scikit-learn. Install this project and notebook dependencies with `pip install -e '.[notebook]'`. The existing sibling virtual environment can also be used. The base classifier weights are downloaded on first use unless already cached. CPU, MPS and CUDA are selected automatically where available; batch size can be lowered for limited memory.

Open `notebooks/multilabel_training.ipynb` and select that environment as the kernel. Run the sections in order. Preparation runs NER on all rows, which can take time. Training is intentionally opt-in: set the notebook switches only when ready. Each task trains separately and requires a fresh run directory. To change the dataset, NER checkpoint, or seed, use a new run directory.

## Workflow

1. `workflow.prepare` validates the sibling dataset and preserves its semantic-group-disjoint splits. It partitions validation by group into checkpoint-selection and threshold-calibration subsets, persists IDs and provenance, and caches predicted NER text. It uses no gold NER tags for classifier inputs. Rows that become empty after removal remain in the data. Overlength NER input fails explicitly instead of silently truncating.
2. `workflow.fit_and_calibrate` trains one independent task using full natural negatives and multi-hot labels; it reloads the best validation-loss checkpoint and selects thresholds only on the calibration subset. It does not evaluate test data. Low-support labels use the task-wide threshold.
3. After all modeling decisions are frozen, call `workflow.final_test` for each task. Test data is never sampled or augmented. Reusing the test results to make changes invalidates its status as a final holdout.
4. `inference.Pipeline` loads all three saved models and the same NER checkpoint; `predict` returns processed text, NER tags, selected labels and per-label scores.

Each `outputs/<run>/<task>/` folder contains `final_model/`, `task_config.json`, `thresholds.json`, calibration metrics and, after final evaluation, test metrics. The run manifest records dataset hashes, validation assignments, processed-record hashes, NER path and fingerprints. Inference checks the loaded NER fingerprint against the run manifest. Cache files are invalidated when source queries or the NER fingerprint change. If training completed but calibration was interrupted, use `workflow.calibrate_task` with the original prepared splits.

Location removal can make different queries identical. `processed_input_audit.json` reports cross-split matches and conflicting labels; final metrics also include seen-versus-unseen test-input slices. These are descriptive checks, not a guarantee against semantic leakage.

## Caveats

- The dataset is synthetic. Test performance does not establish real-world performance; obtain a separately labeled real-query evaluation set.
- The NER model was trained on the same training queries, and the original validation split influenced NER checkpoint selection before it was divided for classifier checkpoint selection and calibration. Classifier training can therefore see cleaner NER outputs than new traffic; calibration is not fully independent of NER selection. Group-based out-of-fold NER predictions and separately reserved NER-selection data are future improvements.
- Location removal follows the documented production concept, but the original serving implementation is unavailable here; exact production formatting is not verified. The NER checkpoint used at inference must match the manifest.
- The baseline uses binary cross-entropy, not the production focal loss; no negative subsampling or typo augmentation is applied. These can be separate experiments after the baseline.
- Rare labels have limited independent validation groups, so their thresholds and reported scores can be unstable. A validation split warning indicates missing coverage, not an instruction to tune on test.

Run offline unit tests from this folder with `python -m unittest discover -s tests`. The tiny model fixtures do not download model weights.