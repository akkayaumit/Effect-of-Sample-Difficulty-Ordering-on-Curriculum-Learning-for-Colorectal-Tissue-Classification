 How to run the code

How to rerun the experiments and rebuild every results table of the paper. Every notebook runs from top to bottom without changes once the data and weights are in the folders below.

## Notebooks and run order

| Step | Notebook | What it does | Output | Paper tables |
|---|---|---|---|---|
| 1 | `CONCH_Features.ipynb` | Extracts frozen CONCH image embeddings once per dataset (`DATASET = 'CRC'` or `'MHIST'`) | `data/CONCH_<dataset>/embeddings/` | – |
| 2 | `MHIST_CL_Nested_v2.ipynb` | Main MHIST experiment: nested hardness scoring, curricula, random order, conventional training | `outputs/CL_MHIST_Nested/` | 3, 5, 6, 7, S2–S4, S9 |
| 3 | `MHIST_Confirmatory_20seeds.ipynb` | Repeated-seed robustness test: boundary proximity E2H vs random order, 20 seeds | `outputs/CL_MHIST_Confirmatory/` | S6–S8 |
| 4 | `Tables_Paper_Supplementary.ipynb` | Trains nothing: reads the outputs of steps 2–4 and writes all results tables (CSV and one Word file) | `outputs/tables/` | 3–7, S1–S9 |

## How the hardness scores are made

Hardness is scored separately inside every training set (every seed, outer fold and training set size), so the test data never influence the order. The training set is split into 4 inner folds; each patch is scored by a model fitted on the other 3 folds, and scores are rescaled within each inner fold (higher = harder).

**ResNet50 scores (Loss, Boundary, Centroid).** There is no separate embedding step and no precomputed ResNet file. Inside the main notebooks, an ImageNet ResNet50 (`torchvision` `IMAGENET1K_V2`) is fine-tuned for 15 epochs on the 3 fitting folds and then applied to the held-out fold. Loss = cross-entropy of the true class (min–max scaled); Centroid = Euclidean distance of the 2048-d feature to its own class centroid, with centroids from the 3 fitting folds (min–max scaled); Boundary = margin m = distance to the nearest other-class centroid − distance to the own centroid, mapped to (0, 1) by 1/(1+exp(2m/std(m))). Nothing has to be prepared for these scores.

**CONCH scores (CONCH Loss, CONCH Boundary, CONCH Centroid).** CONCH (`conch_ViT-B-16`) stays frozen. `CONCH_Features.ipynb` resizes each patch to 224 × 224 (bicubic), normalises it with the CLIP mean and std, and saves the raw 512-d image embedding (`conch_emb_raw.npy`, with `conch_emb_index.pkl` giving the row order). The main notebooks load this file and, inside every inner fold, fit a StandardScaler and an L2 logistic regression (C = 1, lbfgs, max_iter = 5000) on the 3 fitting folds; CONCH Loss is the cross-entropy of its predicted probabilities, and CONCH Centroid and CONCH Boundary use the scaled embeddings in the same way as above.

## Data and weights

```
data/
  MHIST/annotations.csv, MHIST/images/*.png      # MHIST: request access at https://bmirds.github.io/MHIST/
  conch/pytorch_model.bin                        # CONCH: gated, https://huggingface.co/MahmoodLab/CONCH
  swin_base_pretrained.pth                       # downloaded automatically by timm on the first run
```

The ImageNet ResNet50 weights are downloaded automatically by torchvision. The CONCH weights need a Hugging Face account and acceptance of the model licence; download `pytorch_model.bin` into `weights/conch/`.
