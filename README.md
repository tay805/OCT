# OCT

Controlled benchmark of image classifiers and explanation methods for choroidal neovascularization (CNV), diabetic macular edema (DME), drusen and normal optical coherence tomography (OCT) B-scans.

## Status

Step 0 (data preparation and the one-epoch timing check) is implemented. Later steps are added once the timing result has been reviewed.

## Data

| Dataset | Role | Source | Licence |
| --- | --- | --- | --- |
| Kermany OCT2017 | train, val_select, val_tune, test_extended, test | Mendeley Data, doi 10.17632/rscbjbr9sj.3, file ZhangLabData.zip | CC BY 4.0 |
| OCTDL | external test | Mendeley Data, doi 10.17632/sncdhf53xc.4, files OCTDL.zip and OCTDL_labels.csv | CC BY 4.0 |

On the first run the notebook downloads both records from Mendeley Data to the Colab disk, extracts them to `/content/data`, and deletes the archives. Only the Kermany OCT images are extracted; the chest X-ray images in the same archive are skipped. The extracted images are then saved once to Google Drive as uncompressed archives, `cache/kermany.tar` and `cache/octdl.tar`. Later sessions copy and extract these archives instead of downloading again. The URL, size and SHA-256 of each downloaded archive are written to `splits/source_files.json`.

Kermany file names follow `DISEASE-PATIENTID-IMAGENO.jpeg`; the patient ID is taken from the name. OCTDL patient IDs are taken from the `patient_id` column of `OCTDL_labels.csv`.

## Running

Open `notebooks/00_prepare_and_time.ipynb` in Google Colab with a T4 GPU, set `BASE` to a Google Drive folder for the outputs, and run all cells. Every step writes its output to Drive and is skipped when the output already exists, so the notebook can be re-run after a disconnect. Training resumes from the last completed epoch.

Requirements: the Colab runtime (PyTorch, torchvision) plus `requirements.txt`.

## Step 0: data preparation (`scripts/prepare_data.py`)

1. Index all Kermany images whose names match the pattern above; files that do not match are counted and listed.
2. Hash every image: MD5 of the decoded grayscale pixels and a 64-bit perceptual hash.
3. Remove a file that was indexed twice (same name and same pixels).
4. Remove from the training folder every image of a patient who also appears in the official test folder.
5. Split the official training folder by patient with `StratifiedGroupKFold` (10 folds, seed 2026), stratified on each patient's most frequent label. Folds 0 to 6 form `train`, fold 7 `val_select`, fold 8 `val_tune`, fold 9 `test_extended`. The official test folder is `test`.
6. Find image pairs in different subsets whose perceptual hashes differ by at most 4 bits, and remove the image in the lower-priority subset (priority: train < val_select < val_tune < test_extended < test).
7. Check that no patient is in more than one subset; the script stops otherwise.
8. Index OCTDL, map DME to DME and NO to NORMAL, flag the other classes as outside the label space, and flag OCTDL images that are near-duplicates of a Kermany image.
9. Draw the explanation subset: up to 100 images per class from `test`, seed 2026.

## Step 0: timing check (`scripts/train.py --tag timing`)

Trains ResNet-50 and ViT-S/16 for one epoch with seed 0 and the benchmark settings, to estimate the cost of the full benchmark.

## Settings

All training and inference settings are in `configs/benchmark.yaml` and are identical for every model. Defaults of PyTorch and timm not listed there are unchanged.

| Setting | Value |
| --- | --- |
| Input | grayscale replicated to 3 channels, 224 x 224, ImageNet normalisation |
| Augmentation | random resized crop (scale 0.8 to 1.0, ratio 0.9 to 1.1), horizontal flip p = 0.5, rotation within 10 degrees |
| Objective | cross-entropy with inverse-frequency class weights from `train` |
| Optimiser | AdamW, lr 1e-4, weight decay 0.05 |
| Schedule | 1 epoch linear warm-up, cosine decay to 0 |
| Budget | at most 15 epochs, early stopping on `val_select` macro-F1 with patience 4 |
| Batch size | 32 (training), 64 (inference) |
| Precision | automatic mixed precision, fp16 |
| Seeds | 0, 1, 2 |
| Models (timm 1.0.32) | resnet50.a1_in1k, densenet121.tv_in1k, efficientnet_b0.ra_in1k, convnext_tiny.fb_in1k, vit_small_patch16_224.augreg_in1k |

## Output files

| File | Content |
| --- | --- |
| `splits/source_files.json` | URL, size in bytes and SHA-256 of each downloaded archive, and size of each Drive cache archive |
| `cache/kermany.tar`, `cache/octdl.tar` | extracted images, kept so the data are downloaded only once |
| `splits/split.csv` | one row per Kermany image kept: image_id, patient_id, label, subset, fold, official_split, rel_path, md5, height, width |
| `splits/octdl_index.csv` | one row per OCTDL image: image_id, patient_id, eye, label_octdl, label, in_label_space, near_dup_of_kermany, rel_path, md5, height, width |
| `splits/removed.csv` | every removed image with its reason |
| `splits/near_duplicate_pairs.csv` | cross-subset near-duplicate pairs, Hamming distance and the removed image |
| `splits/leakage_report.json` | counts from every check above |
| `splits/counts.json` | images and patients per subset and class, with the SHA-256 of `split.csv` and of the config |
| `splits/xai_subset.csv` | image IDs used for explanation measures |
| `splits/octdl_unmatched.csv` | rows of `OCTDL_labels.csv` without exactly one matching image |
| `results/<tag>/<model>/seed<k>/log.csv` | per-epoch training loss, `val_select` macro-F1, timings and learning rate |
| `results/<tag>/<model>/seed<k>/run.json` | run specification and hash, parameter count, best epoch, wall-clock time, peak memory, software versions |
| `results/<tag>/<model>/seed<k>/best.pt` | weights of the best `val_select` epoch |

A run is skipped only when its `run.json` holds the same run hash, which covers the model, seed, settings and the SHA-256 of `split.csv`; any change re-runs it.
