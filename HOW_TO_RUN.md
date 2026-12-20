# How to run the code

How to rerun the experiments and rebuild every results table and figure of the paper. Every notebook runs from top to bottom once the data, weights and paths are in place.

## Notebooks and run order

| Step | Notebook | What it does | Output | Paper tables and figures |
|---|---|---|---|---|
| 1 | `CONCH_Features.ipynb` | Extracts frozen CONCH image embeddings once per dataset (`DATASET = 'CRC'` or `'MHIST'`) | `data/CONCH_<dataset>/embeddings/` | – |
| 2 | `MHIST_CL_Nested.ipynb` | Main MHIST experiment: nested hardness scoring, curricula (E2H class-stratified, H2E global), random order, annotator agreement, conventional training | `outputs/CL_MHIST_Nested/` | 3, 5, 6, 7, S2–S4, S9, S11 |
| 3 | `MHIST_CL_Nested_v2.ipynb` | Optional: the same experiment with class-stratified H2E, written to the same folder (finished runs are reused) | `outputs/CL_MHIST_Nested/` | S9 (stratified H2E rows) |
| 4 | `MHIST_Confirmatory_20seeds.ipynb` | Repeated-seed robustness test: boundary proximity E2H vs random order, 20 seeds | `outputs/CL_MHIST_Confirmatory/` | S6–S8 |
| 5 | `MHIST_Ordering_NoPacing.ipynb` | All training patches in every epoch in a fixed class-stratified order (Google Colab); reads the hardness files and results of step 2 | `CL_MHIST_Ordering_v1/` on Google Drive | S10 |
| 6 | `CRC_CL_Nested.ipynb` | Same experiment on the CRC dataset | `outputs/CL_CRC_Nested/` | 3, 4, 6, S1, S2, S5 |
| 7 | `Tables_Paper_Supplementary.ipynb` | Trains nothing: reads the outputs of steps 2–4 and 6 and writes the results tables (CSV and one Word file) | `outputs/tables/` | 3–7, S1–S9 |
| 8 | `Paper_Figures.ipynb` | Redraws Figures 1–10 in one style (values typed in Cell 2; Figures 1 and 7 read image folders) | `outputs/figures/` | Figures 1–10 |

Steps 2–6 save every finished run and skip it when restarted, so a run can be stopped and resumed. Table S10 is printed by step 5 (Cells 7 and 8). Table S11 is printed by the hardness diagnostics cell of step 2, and the annotator agreement rows of Tables S3 and S4 (`Annot_E2H_strat`, `Annot_H2E`) are in its results tables.

## Paths

The folders are set at the top of Cell 1 (Cell 0 for the Colab notebook). `CRC_CL_Nested.ipynb` keeps the local paths and the outputs of the run reported in the paper (Windows, RTX 5080), so the results can be checked without rerunning it; change `DATA_DIR`, `SWIN_WEIGHTS`, `CONCH_EMB_DIR` and `REPORT_DIR` to your own folders before running it. `MHIST_Ordering_NoPacing.ipynb` runs on Google Colab: set `DRIVE`, `V4_DIR` (the output folder of `MHIST_CL_Nested.ipynb`) and `REPORT_DIR` in Cell 0.

## CRC partitions and predictions

The CRC images are available from the corresponding author on request, so the patches are identified by anonymous IDs (`adenomatous_0001`, …, `normal_6134`); the key that links the IDs to the image files is provided with the data.

- `CRC_partitions_by_class.csv`: one row per patch. `test_fold_seed<s>` is the outer test fold (1–5) of the patch for each seed; `in_train_<010|025|050>_seed<s>_fold<k>` is 1 if the patch is in the 10%, 25% or 50% training set of that seed and fold. The 100% training set of a fold is every patch outside its test fold. `CRC_CL_Nested.ipynb` (Cell 5b) writes the same file with the original file names.
- `predictions/CRC_test_predictions_seed<s>.zip`: one CSV per seed, training set size and fold (`seed<s>_frac<size>_fold<k>.csv`) with the patch ID, the true class (0 adenomatous, 1 cancer, 2 inflamed, 3 normal) and the predicted probability of each class for each strategy (`<strategy>__p_<class>`). Predictions are provided for all runs except eight strategies at the full training set size (conventional training, random order and the six H2E orders with linear pacing), which were run with an earlier version of the notebook that did not store predictions; their per-run results are in the notebook outputs.

## Notes on the CRC notebook

Besides the strategies reported in the paper, `CRC_CL_Nested.ipynb` also trains conventional training (`Full`) and a combined score (`Comb_L_B_CL_CB`), which are not reported. Its own statistical tests (Cell 9) use the test-to-training ratio of each run in the corrected resampled t-test (0.25 at 100%, larger at reduced sizes), so its confidence intervals at 10–50% are wider than in Table S2. The paper tables use a fixed ratio of 0.25 and are produced by `Tables_Paper_Supplementary.ipynb`. No CRC comparison is significant under either choice.

## How the hardness scores are made

Hardness is scored separately inside every training set (every seed, outer fold and training set size), so the test data never influence the order. The training set is split into 4 inner folds; each patch is scored by a model fitted on the other 3 folds, and scores are rescaled within each inner fold (higher = harder).

**ResNet50 scores (Loss, Boundary, Centroid).** There is no separate embedding step and no precomputed ResNet file. Inside the main notebooks, an ImageNet ResNet50 (`torchvision` `IMAGENET1K_V2`) is fine-tuned for 15 epochs on the 3 fitting folds and then applied to the held-out fold. Loss = cross-entropy of the true class (min–max scaled); Centroid = Euclidean distance of the 2048-d feature to its own class centroid, with centroids from the 3 fitting folds (min–max scaled); Boundary = margin m = distance to the nearest other-class centroid − distance to the own centroid, mapped to (0, 1) by 1/(1+exp(2m/std(m))). Nothing has to be prepared for these scores.

**CONCH scores (CONCH Loss, CONCH Boundary, CONCH Centroid).** CONCH (`conch_ViT-B-16`) stays frozen. `CONCH_Features.ipynb` resizes each patch to 224 × 224 (bicubic), normalises it with the CLIP mean and std, and saves the raw 512-d image embedding (`conch_emb_raw.npy`, with `conch_emb_index.pkl` giving the row order). The main notebooks load this file and, inside every inner fold, fit a StandardScaler and an L2 logistic regression (C = 1, lbfgs, max_iter = 5000) on the 3 fitting folds; CONCH Loss is the cross-entropy of its predicted probabilities, and CONCH Centroid and CONCH Boundary use the scaled embeddings in the same way as above.

## Data and weights

```
data/
  MHIST/annotations.csv, MHIST/images/*.png      # MHIST: request access at https://bmirds.github.io/MHIST/
  colon_4_class/<adenomatous|cancer|inflamed|normal>/   # CRC: available from the corresponding author on request
weights/
  conch/pytorch_model.bin                        # CONCH: gated, https://huggingface.co/MahmoodLab/CONCH
  swin_base_pretrained.pth                       # downloaded automatically by timm on the first run
```

The ImageNet ResNet50 weights are downloaded automatically by torchvision. The CONCH weights need a Hugging Face account and acceptance of the model licence; download `pytorch_model.bin` into `weights/conch/`.

## Setup

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
jupyter notebook
```

## Settings used in the paper

Swin-B (`swin_base_patch4_window7_224`, ImageNet), whole network fine-tuned; AdamW, learning rate 1e-4, weight decay 1e-4, batch 64, 30 epochs, cosine schedule to 1e-6, mixed precision; plain cross-entropy. The ResNet50 scoring model uses the same optimizer and augmentation for 15 epochs with a cosine schedule. Pacing starts with 33% of the training set and reaches 100% at epoch 26 (linear, square-root or step). On both datasets, easy-to-hard orders are class-stratified (the same share of each class at every epoch), while hard-to-easy orders and the random order are global (all patches ranked together). Results are taken from the last epoch. Seeds 42–44 with 5 outer folds; the robustness test uses seeds 1000–1019.
