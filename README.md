# OCT

Code for a controlled benchmark of image classifiers and explanation methods for choroidal neovascularization (CNV), diabetic macular edema (DME), drusen and normal optical coherence tomography (OCT) B-scans, and for a fusion method that targets DME scans called CNV on an external dataset.

## What the study does

1. Splits Kermany OCT2017 by groups of linked patient IDs, with checks for exact and near-duplicate images across subsets.
2. Trains five ImageNet-pretrained classifiers (ResNet-50, DenseNet-121, EfficientNet-B0, ConvNeXt-T, ViT-S/16) with identical settings and three seeds each.
3. Evaluates them on the official Kermany test set and on OCTDL as an external test set, with paired tests and Holm correction.
4. Evaluates Grad-CAM, Grad-CAM++, Integrated Gradients and attention rollout by deletion and insertion curves, a model-randomisation check and a noise-stability check.
5. Measures inference time and memory.
6. Describes the OCTDL DME scans that the models miss.
7. Fits two fusion rules on Kermany val_tune only and tests them once on Kermany test and OCTDL. M2 (disagreement-triggered DME rescue) with the blur check is the proposed method; M1 (stacking) is reported as a comparator.
8. Tests the method per seed, without each model, across its threshold, per patient and under image corruptions, and explains the rescued scans.

## Repository layout

| Path | Content |
| --- | --- |
| `notebooks/run.ipynb` | Colab launcher |
| `scripts/pipeline.py` | runs the stages in `configs/pipeline.yaml` |
| `scripts/*.py` | one script per stage or step, described below |
| `octbench/` | shared code: data indexing and hashing, image cache, training, prediction, metrics, explanations, fusion and corruptions |
| `configs/benchmark.yaml` | every setting of every stage |
| `configs/pipeline.yaml` | the list of stages |
| `splits/` | the patient-level split of the reported run (`split.csv`) and its leakage and count reports |
| `results/` | result files of the reported run: training logs, metrics, fusion, robustness, explanation and compute summaries, and `results_manifest.csv` |

Some keys in `configs/benchmark.yaml` (`split.group_by`, `split.subset_priority`, `train.augment_on`, `xai.ig_baseline`, `blur_gate.measure`) describe fixed choices rather than switch them. They are part of the settings hashes that decide whether outputs are up to date, so they are kept.

## Data

| Dataset | Role | Source | Licence |
| --- | --- | --- | --- |
| Kermany OCT2017 | train, val_select, val_tune, test_extended, test | Mendeley Data, doi 10.17632/rscbjbr9sj.3, file ZhangLabData.zip | CC BY 4.0 |
| OCTDL | external test | Mendeley Data, doi 10.17632/sncdhf53xc.4, files OCTDL.zip and OCTDL_labels.csv | CC BY 4.0 |

Kermany: place `ZhangLabData.zip` from the Mendeley Data record in `USE_YOUR_PATH/raw/kermany/`. Mendeley Data refuses automated downloads from Colab (HTTP 403), so the file is downloaded once in a browser. The notebook checks the file against the size and SHA-256 published by Mendeley Data for version 3 (8,441,154,111 bytes; SHA-256 acbc42869440eec719361942d0ba560f132742230262f22e78bfb93eb5ea4563), extracts the OCT images (the chest X-ray images in the same archive are skipped), and saves them once as the uncompressed archive `USE_YOUR_PATH/cache/kermany.tar`. Later sessions extract `cache/kermany.tar` only. If no file is supplied, the notebook tries the download itself and stops with an explanation when it is refused.

OCTDL is supplied by the user: place `OCTDL.zip` (or its extracted folder) and `OCTDL_labels.csv` in `USE_YOUR_PATH/raw/octdl/`. The notebook copies or extracts it to the Colab disk in each session.

Kermany file names follow `DISEASE-PATIENTID-IMAGENO.jpeg`; the patient ID is taken from the name. OCTDL patient IDs are taken from the `patient_id` column of `OCTDL_labels.csv`.

## Running

`notebooks/run.ipynb` is a fixed launcher: keep one copy in Google Drive and open it in Colab with a T4 GPU. It mounts Drive, clones or updates this repository, installs `requirements.txt`, and runs `scripts/pipeline.py`, which executes the stages listed in `configs/pipeline.yaml` in order. Code changes arrive through the repository, so the notebook itself does not need to be replaced. Set `BASE` in its first cell to the Drive folder for data and outputs (USE_YOUR_PATH). The notebook clones the repository with a GitHub fine-grained personal access token (read-only access to repository contents) stored as the Colab secret `GITHUB_TOKEN`. The notebook in this repository is the executed copy of the reported run, with the Drive path replaced by USE_YOUR_PATH; its output shows every stage of the final run, most of them skipping because their outputs already existed.

| Stage | What it does |
| --- | --- |
| data | downloads, verifies and caches Kermany; copies OCTDL from `raw/octdl` |
| prepare | runs `scripts/prepare_data.py` |
| inspect | runs `scripts/inspect_neardup.py`: summarises the candidate pairs by Hamming distance, SSIM and label, and draws the 15 confirmed pairs with the lowest SSIM and the 15 rejected pairs with the highest SSIM side by side |
| cache | resizes every image in `split.csv` once to 256 x 256 (grayscale, bilinear) into a local array, `/content/cache/kermany/images.u8`, rebuilt in each session in resumable blocks of 2,000 images |
| train | trains the five classifiers in `configs/benchmark.yaml` on `train` with early stopping on `val_select` (tag `benchmark`), seed 0 for all models first, then seed 1, then seed 2; finished runs are skipped |
| predict | caches OCTDL images the same way as Kermany, checks each `best.pt` against the hash in its `run.json`, and writes per-image softmax outputs for `val_select`, `val_tune`, `test_extended`, `test` and OCTDL; finished files are skipped |
| metrics | computes the metrics of each run and of the seed-averaged softmax on the official test set and on OCTDL images inside the label space, the pairwise model comparisons and the OCTDL out-of-label-space predictions (`scripts/metrics.py`) |
| explain | for seed 0 of each model, computes Grad-CAM, Grad-CAM++, Integrated Gradients (black baseline, 50 steps) and, for ViT-S/16, attention rollout on the explanation subset, with deletion and insertion AUC, the model-randomisation and noise-stability Spearman correlations and the time per map; then compares explainers within each model and models for Grad-CAM (`scripts/explain.py`, `scripts/xai_stats.py`) |
| compute | times inference of each model's seed-0 checkpoint on the official test images at batch 64 with fp16: 10 warm-up batches, then 50 timed batches with CUDA synchronised, forward pass and softmax timed separately from preprocessing; records peak inference memory, GPU, driver, CUDA, PyTorch and timm versions, and collects parameters, training time and peak training memory from `run.json` and seconds per explanation map (`scripts/compute.py`) |
| analysis | describes the OCTDL DME scans the benchmark models miss: misses per run, scans missed or found by all models, the any-model upper bound, the ensemble's misses and what they are called, clustering by patient, and image size of found and missed scans (`scripts/gap_analysis.py`) |
| fusion | fits two fixed fusion rules on the seed-averaged softmax of the five models using Kermany val_tune only, then applies them once to the official test set and OCTDL, and compares them with the mean-softmax ensemble, ResNet-50 and ConvNeXt-T (`scripts/fusion.py`) |
| robustness | for all 15 runs, predicts the official test set and OCTDL under Gaussian noise, Gaussian blur, contrast reduction and width down-then-up resampling at three severities each (`scripts/corrupt_predict.py`); explains every OCTDL DME scan with Grad-CAM for DME from the seed-0 checkpoint of the model with the highest DME probability and measures the share of the map inside an approximate retina band (`scripts/rescue_explain.py`); then evaluates M2 with a blur check (`scripts/blur_gate.py`) and analyses M2 per seed, leaving one model out, across tau, per patient and under each corruption (`scripts/robustness.py`) |
| figures | draws the paper figures as PDF into `figures/`: the decision rule with the fitted threshold and sharpness cut-off (`fig1_method.pdf`), OCTDL DME sensitivity and Kermany CNV called DME under each corruption for the ensemble, ConvNeXt-T, the proposed rule (M2) and the rule with the sharpness check (`fig2_corruptions.pdf`), and the Grad-CAM maps of the rescued OCTDL scans (`fig3_rescued_gradcam.pdf`) (`scripts/figures.py`) |
| release | records the Python, package, CUDA and GPU versions and writes `results/results_manifest.csv` with the size and SHA-256 of every split and result file except checkpoints, maps and caches (`scripts/release.py`) |

When every training run, prediction, explanation, compute and robustness output exists, the data and cache stages are skipped, so later stages run without restoring the images. Training all 15 runs took 20.8 hours on one T4 (`results/compute/benchmark/training_per_run.csv`); the other stages were not timed as a whole.

Every step can be interrupted at any point and resumed by running all cells again:

| Step | What is kept in Drive | On re-run |
| --- | --- | --- |
| Kermany download | partial file `cache/kermany.zip.part`, then `cache/kermany.zip`, then `cache/kermany.tar` | continues the download, or skips it once the zip or tar exists |
| Extraction to the Colab disk | marker file written only after a complete extraction | repeats an incomplete extraction |
| Image hashing | `splits/hash_cache/<dataset>/part_*.csv`, one file per 5,000 images, written atomically | hashes only images not yet in the cache |
| Data preparation | `splits/prepare_done.json`, written last | skipped when the split settings are unchanged |
| Training | `last_state.pt` (model, optimiser, scheduler, scaler, epoch, batch position), saved every 10 minutes and at the end of every epoch, written atomically | continues from the saved batch with the same per-epoch image order; a finished run is skipped |

The per-epoch image order depends only on the seed and the epoch, so a resumed epoch sees the remaining images in the same order. Random augmentation draws after a resume are not identical to an uninterrupted run. The number of resumes is recorded in `log.csv` and `run.json`; time measurements from resumed runs include repeated work since the last save.

## Data preparation (`scripts/prepare_data.py`)

1. Index all Kermany images whose names match the pattern above; files that do not match are counted and listed.
2. Hash every image: MD5 of the decoded grayscale pixels and a 64-bit perceptual hash.
3. Remove a file that was indexed twice (same name and same pixels).
4. Find candidate pairs of images from different patients whose perceptual hashes differ by at most 4 bits. Confirm a candidate as a near-duplicate only if the structural similarity index (SSIM) of the two grayscale images resized to 256 x 256 is at least 0.95. SSIM values are cached in `splits/ssim_cache/` so the step resumes after an interruption.
5. Link patient IDs into split groups: two patient IDs join the same group when they share a pixel-identical image (same MD5) or a confirmed near-duplicate pair, and links are followed transitively. The group size distribution and the largest group are reported.
6. Remove from the training folder every image of a group that contains an image of the official test folder. Images of the same patient ID and images of linked patient IDs are counted separately.
7. Split the official training folder by group with `StratifiedGroupKFold` (10 folds, seed 2026), stratified on each group's most frequent label. Folds 0 to 6 form `train`, fold 7 `val_select`, fold 8 `val_tune`, fold 9 `test_extended`. The official test folder is `test`.
   When the split settings change, the previous split files are copied to `splits/archive/<first 12 characters of the old settings hash>/` before they are replaced.
   Check that no group, no patient and no confirmed near-duplicate pair is in more than one subset; the script stops otherwise.
8. Index OCTDL, map DME to DME and NO to NORMAL, flag the other classes as outside the label space, and flag OCTDL images that are confirmed near-duplicates of a Kermany image (same two-step rule).
9. Draw the explanation subset: up to 100 images per class from `test`, seed 2026.

## Training settings

All training and inference settings are in `configs/benchmark.yaml` and are identical for every model. Defaults of PyTorch and timm not listed there are unchanged.

| Setting | Value |
| --- | --- |
| Input | grayscale image resized once to 256 x 256 (bilinear) and cached; replicated to 3 channels, 224 x 224, ImageNet normalisation |
| Augmentation (on the GPU, per image) | random resized crop of the 256 x 256 image to 224 x 224 (scale 0.8 to 1.0, ratio 0.9 to 1.1), horizontal flip p = 0.5, rotation within 10 degrees |
| Evaluation preprocessing | 256 x 256 cached image resized to 224 x 224 (bilinear, antialiased), no test-time augmentation |
| Objective | cross-entropy with inverse-frequency class weights from `train` |
| Optimiser | AdamW, lr 1e-4, weight decay 0.05 |
| Schedule | 1 epoch linear warm-up, cosine decay to 0 |
| Budget | at most 15 epochs, early stopping on `val_select` macro-F1 with patience 4 |
| Batch size | 32 (training), 64 (inference) |
| Precision | automatic mixed precision, fp16 |
| Seeds | 0, 1, 2 |
| Models (timm 1.0.32) | resnet50.a1_in1k, densenet121.tv_in1k, efficientnet_b0.ra_in1k, convnext_tiny.fb_in1k, vit_small_patch16_224.augreg_in1k |

## Metrics and statistics

Metric details: macro-F1 and balanced accuracy average over the classes present in the evaluated set (on OCTDL: DME and NORMAL), and predictions into absent classes are counted. Sensitivity and AUROC of an absent class are left empty. ECE uses 15 equal-width confidence bins. Pairwise comparisons use the seed-averaged softmax: Wilcoxon signed-rank on per-image Brier scores (zero differences dropped and counted) and on per-group mean Brier scores, exact McNemar on per-image correctness, and a paired bootstrap of the macro-F1 difference. All bootstraps draw 10,000 resamples of split groups (Kermany) or patients (OCTDL) with seed 2026; a bootstrap p-value of 0 means below 1/10,000. Holm correction is applied over the 10 model pairs within each test and dataset. A pair is called better only if the Holm-adjusted p-value is below 0.05 and the 95% interval excludes 0.

## Explanations

maps are computed for the predicted class on the 224 x 224 evaluation input. Grad-CAM and Grad-CAM++ use the layers in `xai.target_layers` (for ViT-S/16 the patch tokens entering the last block, without the class token). Deletion and insertion replace 2% of the pixels per step with a Gaussian-blurred copy (sigma 10 px), in order of attribution, and integrate the predicted-class probability over 51 points with the trapezoid rule. The randomisation check compares each map with the map from the same architecture with all weights randomly initialised (seed 2026); comparisons use the absolute Spearman correlation, so values closer to 0 are better. The stability check adds Gaussian noise of SD 0.01 in normalised units (seed 2026 plus the chunk start). Maps are saved at 56 x 56 for figures. Comparisons use the Wilcoxon signed-rank test, a 95% bootstrap interval of the mean difference over 10,000 resamples of split groups, the matched-pairs rank-biserial correlation, and Holm correction within each model and measure.

## Fusion

M1 is an L2 multinomial logistic regression on 25 features per image (the log of each model's seed-averaged probabilities, the standard deviation of each class probability across models, and the entropy of the mean probabilities), standardised with val_tune statistics; C is chosen from `fusion.m1_c_grid` by 5-fold StratifiedGroupKFold on `group_id` (seed 2026) for macro-F1, ties going to the smaller C, then refitted on all of val_tune. M2 starts from the mean-softmax ensemble and changes a CNV prediction to DME when at least one model predicts DME and the largest single-model DME probability is at least tau; tau is the smallest value from 0.30 to 0.95 in steps of 0.05 at which the share of val_tune CNV images called DME is at most 0.5 percentage points above the ensemble's share. OCTDL is not used for fitting or choosing anything. Endpoints: OCTDL DME sensitivity (primary); OCTDL NORMAL called DME, Kermany test CNV called DME and Kermany test macro-F1 (safety); OCTDL macro-F1 and Kermany test DME sensitivity (secondary). Rates are compared with the exact McNemar test and macro-F1 with the paired bootstrap, both with 95% intervals over 10,000 resamples of groups (Kermany) or patients (OCTDL), and Holm correction within each endpoint and dataset across the six method-comparator pairs. A difference is called significant only when the Holm p-value is below 0.05 and the interval excludes 0. ConvNeXt-T is a post hoc comparator, because it was identified as the best model on OCTDL.

The proposed method is M2 with the blur check described below.

## Robustness

M2 keeps tau = 0.55 from the fusion stage, except in the leave-one-model-out analysis, where tau is refitted on val_tune with the same rule for each set of four models. Corruptions are applied to the cached 256 x 256 image scaled to 0 to 1 before the evaluation resize: noise SD 0.02, 0.05 and 0.1 (seed 2026 plus the batch start); blur sigma 1, 2 and 3 px; contrast factors 0.8, 0.6 and 0.4 around the image mean; width resampled to 75%, 50% and 35% and back. Patient-level results count a DME patient as found if any scan, or more than half of the scans, is called DME. The retina band is the region between the first and last pixel above Otsu's threshold in each column of the image blurred with sigma 3 px; it is approximate and is shown in the figures. Comparisons of M2 with a reference use the exact McNemar test on DME scans (or patients) with a 95% bootstrap interval over patients, and Holm correction within each table.

Blur check (added after the robustness results showed that M2 calls many CNV images DME under blur, so it is a post hoc analysis): the sharpness of an image is the variance of the 3 x 3 Laplacian of the cached 256 x 256 image scaled to 0 to 1, after any corruption. The threshold is the 1st percentile of sharpness on Kermany val_tune. Below it, M2 falls back to the mean-softmax ensemble. The check is compared with the ensemble, M2 and ConvNeXt-T on OCTDL DME sensitivity and on Kermany test CNV called DME, without and with each corruption, using exact McNemar tests, 95% bootstrap intervals over patients or groups, and Holm correction within each dataset and reference.

## Output files

| File | Content |
| --- | --- |
| `splits/source_files.json` | API address, file name, size and SHA-256 of the Kermany download with the result of the check against Mendeley Data, size of `cache/kermany.tar`, and size and SHA-256 of every file in `raw/octdl` |
| `cache/kermany.tar` | extracted Kermany OCT images, kept so the data are downloaded only once |
| `splits/hash_cache/` | per-image MD5 and perceptual hash, used to resume hashing |
| `splits/prepare_done.json` | marker written when data preparation has finished |
| `splits/split.csv` | one row per Kermany image kept: image_id, patient_id, group_id, label, subset, fold, official_split, rel_path, md5, height, width |
| `splits/octdl_index.csv` | one row per OCTDL image: image_id, patient_id, eye, label_octdl, label, in_label_space, near_dup_of_kermany, rel_path, md5, height, width |
| `splits/removed.csv` | every removed image with its reason |
| `splits/near_duplicate_pairs.csv` | candidate pairs of images from different patients with their patient IDs, final subsets (`removed` if the image was dropped), Hamming distance, SSIM and whether the pair is confirmed |
| `splits/archive/` | split files from earlier split settings, kept for before/after comparison |
| `splits/leakage_report.json` | counts from every check above |
| `splits/counts.json` | images and patients per subset and class, with the SHA-256 of `split.csv` and of the config |
| `splits/neardup_summary.json` | near-duplicate pairs by Hamming distance, by label pair and by subset pair, with the fraction of pairs that share a label |
| `splits/neardup_pairs.png`, `splits/neardup_sample.csv` | the drawn pairs and their IDs |
| `splits/xai_subset.csv` | image IDs used for explanation measures |
| `splits/octdl_unmatched.csv` | rows of `OCTDL_labels.csv` without exactly one matching image |
| `results/<tag>/<model>/seed<k>/log.csv` | per-epoch training loss, `val_select` macro-F1, timings and learning rate |
| `results/<tag>/<model>/seed<k>/run.json` | run specification and hash, parameter count, best epoch, wall-clock time, number of resumes, peak memory, software versions |
| `results/<tag>/<model>/seed<k>/last_state.pt` | resume state of an unfinished run; deleted when the run finishes |
| `results/<tag>/<model>/seed<k>/best.pt` | weights of the best `val_select` epoch |
| `results/predictions/<tag>/<model>/seed<k>/<set>.csv` | image_id, label_index (-1 for OCTDL classes outside the label space), softmax probability per class, pred_index; `<set>` is `kermany_<subset>` or `octdl` |
| `results/metrics/<tag>/per_run.csv` | all metrics per model, seed and dataset, plus a `mean_softmax` row per model |
| `results/metrics/<tag>/summary_mean_sd.csv` | mean and SD over seeds of every metric |
| `results/metrics/<tag>/pairwise.csv` | differences, intervals, raw and Holm-adjusted p-values, effect sizes and verdicts for every model pair |
| `results/xai/<tag>/<model>/seed<k>/measures.csv` | per image and explainer: label, prediction, deletion and insertion AUC, randomisation and stability Spearman, seconds per map |
| `results/xai/<tag>/<model>/seed<k>/maps_<explainer>_<start>.npz` | maps at 56 x 56 (float16) with image IDs |
| `results/metrics/<tag>/xai_summary.csv` | mean, median and SD of each explanation measure per model and explainer |
| `results/metrics/<tag>/xai_pairwise.csv` | explainer and model comparisons with intervals, raw and Holm-adjusted p-values, effect sizes and verdicts |
| `results/compute/<tag>/compute_summary.csv` | per model: parameters, training hours (mean and SD over seeds), epochs, peak training memory, inference and preprocessing ms per image, peak inference memory, software versions |
| `results/compute/<tag>/training_per_run.csv` | training time, epochs, peak memory and resumes of every run |
| `results/compute/<tag>/explain_seconds.csv` | mean seconds per explanation map per model and explainer |
| `results/fusion/<tag>/fit.json` | chosen C and its cross-validated macro-F1, M1 coefficients, chosen tau and the val_tune counts behind it |
| `results/fusion/<tag>/m2_tau_search.csv` | val_tune CNV-called-DME share and changed images for every tau |
| `results/fusion/<tag>/m1_model.pkl` | fitted M1 model with its standardisation |
| `results/fusion/<tag>/kermany_test_predictions.csv`, `octdl_predictions.csv` | M1 probabilities and the predictions of every method per image |
| `results/fusion/<tag>/endpoints_by_method.csv` | endpoint values for M1, M2, the ensemble, the majority vote and each model |
| `results/fusion/<tag>/paired_tests.csv` | every method-comparator comparison per endpoint with interval, p, Holm p and verdict |
| `results/fusion/<tag>/decision.csv` | per method and comparator: primary verdict, safety endpoints that got worse, and whether the protocol calls it an improvement |
| `results/fusion/<tag>/changed_decisions.csv` | images where M1 or M2 differs from the ensemble, with each model's prediction and DME probability |
| `results/robustness/<tag>/corrupt/<model>/seed<k>/<dataset>__<corruption>_<severity>.csv` | class probabilities under each corruption |
| `results/robustness/<tag>/r1_per_seed.csv`, `r1_per_seed_summary.csv` | ensemble and M2 per training seed, and mean and SD over seeds |
| `results/robustness/<tag>/r2_leave_one_model_out.csv` | M2 with each model left out, its refitted tau and test against the four-model ensemble |
| `results/robustness/<tag>/r2_tau_curve.csv`, `r2_tau_curve.png` | M2 endpoints on val_tune, the official test set and OCTDL for every tau |
| `results/robustness/<tag>/r3_patient_level.csv`, `r3_patient_level_tests.csv` | OCTDL patient-level DME and NORMAL results and tests of M2 against the references |
| `results/robustness/<tag>/r4_corruptions.csv`, `r4_corruption_tests.csv` | endpoints under each corruption and tests of M2 against the ensemble and ConvNeXt-T |
| `results/robustness/<tag>/rescue/octdl_dme_rescue.csv`, `octdl_dme_rescue_summary.csv` | per OCTDL DME scan: rescued, found or missed, models voting DME, explained model, share of Grad-CAM inside the retina band |
| `results/robustness/<tag>/rescue/rescued_gradcam.png`, `found_by_ensemble_gradcam.png` | image and Grad-CAM overlay with the retina band outline |
| `results/robustness/<tag>/blur_gate/sharpness.csv`, `gate_fit.json`, `gate_sharpness_summary.csv` | sharpness per image and condition, the threshold, and the share of images falling back to the ensemble |
| `results/robustness/<tag>/blur_gate/gate_endpoints.csv`, `gate_tests.csv` | DME calls per true class for the checked M2, M2, the ensemble and ConvNeXt-T, and the paired tests |
| `results/metrics/<tag>/octdl_out_of_label_space.csv` | predicted-class counts for OCTDL classes outside the label space |
| `results/predictions/<tag>/<model>/seed<k>/meta.json` | checkpoint, split and OCTDL index hashes the predictions came from, and the sets finished |
| `results/analysis/<tag>/octdl_dme_gap.json` | output of the analysis stage |
| `results/environment.json` | Python, package, CUDA and GPU versions of the last run (reported run: Python 3.13.18, torch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0, Tesla T4) |
| `results/results_manifest.csv` | path, size and SHA-256 of every split and result file except checkpoints, maps and caches |

A run is skipped only when its `run.json` holds the same run hash, which covers the model, seed, settings and the SHA-256 of `split.csv`; any change re-runs it.

## Checking a reproduction

The `splits/` and `results/` folders of this repository hold the files of the reported run that the paper's tables and figures are drawn from. Model checkpoints, per-image explanation maps and per-image predictions under corruption are not included because of their size; the pipeline regenerates them. Every included file is listed with its SHA-256 in `results/results_manifest.csv`.

`results/results_manifest.csv` lists the SHA-256 of every split and result file of the reported run. After a full run, `scripts/release.py` writes the same file for the new run, so the two can be compared file by file. Training on a GPU is not bit-for-bit deterministic, so files downstream of training may differ in the last digits; the split files do not depend on the GPU.

## Licence

Code: MIT, see `LICENSE`. Data: CC BY 4.0, as given by the two Mendeley Data records above; the images are not included in this repository; `splits/split.csv` lists file names, patient identifiers and labels only.
