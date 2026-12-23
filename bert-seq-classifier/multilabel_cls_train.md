Steps to train a classifier
## 1. Set up and choose a task
The modeling README says to install the modeling package, change into its src directory, and run the Metaflow flow. Valid task types are amenities, listing_type, and listing_status. Each task selects its own data files, label set, and annotation field in the flow’s multi_label_model_flow.py:252-325, with those task definitions in multi_label_constants.py:105-190.

The README’s example can be run as one line: python multi_label_model_flow.py --environment=fast-bakery --no-pylint run --debug True --s3_output_destination "s3://<your-bucket>/<your-prefix>" --experiment_name "scratch" --model_task_type "amenities". For a full training run, omit --debug True: debug mode uses at most 1,000 real samples and trains for just one epoch. The README documents installation and the flow command in the README.md:1-24 and README.md:55-72.

For a BERT backbone rather than the maintained DistilBERT default, set --model_name bert-base-uncased. Other optional flow parameters include --negative_sample_ratio, --typo_probability, --test_rows, and --output_dir; their defaults are declared in the multi_label_model_flow.py:198-249.

## 2. Load and split the task’s data
The flow downloads the task’s configured JSON data from S3 and deduplicates examples by normalized query text. It then builds a multilabel-stratified split map, keyed by query, so later steps can recreate the same split. The split code is in multi_label_model_flow.py:50-162.

The configured split is 80% training, 7% validation, 6% threshold tuning, and 7% test. Each split has a distinct role: training updates model weights, validation informs checkpoint selection, the threshold split calibrates per-label decision cutoffs, and test provides the held-out final evaluation. The ratios are in multi_label_constants.py:14-16.

## 3. Prepare text and labels
The trainer reads text from the query field and labels from the task-specific annotation field, such as amenities_annotation. It does not run NER as part of training. It normalizes missing or malformed annotations to empty lists, drops labels not in the task’s label map, and converts each example’s labels into a multi-hot vector—one 1/0 value per possible label. This preparation is implemented in multi_label_model.py:337-411.

The tokenizer pads or truncates inputs to 128 tokens. Typo augmentation is controlled by typo_probability, defaulting to 0.1. The tokenizer and collator are in multi_label_model.py:434-448.

Important input check: serving-time inference runs NER and removes location-tagged tokens before passing the remaining text to the multilabel models (inference preprocessing, model_inference_utils.py:487-527). Training does not do that transformation itself; it uses whatever text is already in query. Confirm that the training queries have the same kind of non-location text that inference supplies, or the model may train and serve on different input formats.

For amenities, the current flow also loads its configured synthetic dataset and adds it to the training split only. In debug mode, it limits that synthetic data to 200 samples. Listing-type and listing-status training do not currently configure synthetic files (task metadata, multi_label_model_flow.py:327-392).

## 4. Initialize and train the model
The flow builds a fixed label-to-ID mapping and initializes a Hugging Face sequence-classification model with problem_type="multi_label_classification". The default backbone is distilbert-base-uncased; model_name overrides it. See multi_label_model.py:109-304 and multi_label_constants.py:1-10.

## Main training settings:

Learning rate: 2×10−5 
Maximum epochs: 200 by default
Batch size: 128 by default; the flow uses 512 if the detected GPU has more than 20 GB VRAM
Loss: multilabel focal loss with γ=2 and 𝛼=0.25
Evaluation and saving: once per epoch
Checkpoint selection: lowest validation loss
Early stopping: patience of 10 evaluations, with a 0.0001 improvement threshold

These settings are in multi_label_model.py:449-508, multi_label_model.py:66-104, and multi_label_model_flow.py:327-355. Training also reports micro-F1 and accuracy at probability thresholds from 0.1 through 0.9, but those metrics do not determine the best checkpoint; validation loss does (multi_label_model.py:412-433).

## 5. Tune the decision thresholds
After fitting, the flow uses the separate threshold split—not the test set—to choose a threshold for each label. The search covers 0.30 up to (but not including) 0.80 in 0.01 increments. Amenities tune an F-beta sweep; the other tasks tune F0.5. Thresholds are saved with the model (threshold configuration, multi_label_model.py:507-554).

## 6. Test, export, and save
The flow evaluates on the held-out test split. It reports exact-match multilabel accuracy and micro precision, recall, and F1; per-label precision, recall, F1, support, and thresholds are available from the model evaluation methods (test metrics).

It saves the final Hugging Face model, tokenizer, task type, and threshold settings under final_model/ in the configured S3 experiment folder. The next flow step exports a base ONNX model, and the final step tests the saved model (flow steps).

Two evaluation caveats
The same collator is used for training and validation, so typo augmentation can affect validation text as well as training text. That can add noise to validation-loss checkpoint selection.
Negative examples are subsampled during preprocessing, including when preparing test data. Consequently, test metrics reflect the sampled negative-to-positive ratio rather than necessarily the full, naturally occurring test distribution (negative sampling and preprocessing, multi_label_model.py:856-880).
So the practical sequence is: choose a task, verify that its query text matches serving-time input, run the flow without debug for a full train, review the threshold-tuning and test metrics, then use the saved S3 final_model/ artifact for inference.