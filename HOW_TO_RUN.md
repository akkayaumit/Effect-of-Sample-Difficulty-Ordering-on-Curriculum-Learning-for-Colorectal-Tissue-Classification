# How to run the code

## Run order

| Step | Notebook | Needs | Output folder |
|---|---|---|---|
| 1 | `CONCH_Features.ipynb` | images; set `DATASET = 'CRC'` or `'MHIST'` and run once per dataset | `data/CONCH_<dataset>/embeddings/` |
| 2 | `MHIST_CL_Nested.ipynb` | MHIST images, step 1 | `outputs/CL_MHIST_Nested/` |
| 3 | `MHIST_Confirmatory_20seeds.ipynb` | MHIST images | `outputs/CL_MHIST_Confirmatory/` |
| 4 | `MHIST_Ordering_NoPacing.ipynb` | MHIST images, the output folder of step 2 | `outputs/CL_MHIST_Ordering/` |
| 5 | `CRC_CL_Nested.ipynb` | CRC images, step 1 | `outputs/CL_CRC_Nested/` |
| 6 | `Tables_Paper_Supplementary.ipynb` | outputs of steps 2, 3 and 5 (trains nothing) | `outputs/tables/` |

Run each notebook from top to bottom. Steps 2–5 save every finished run and skip it when restarted, so a run can be stopped and resumed at any time, and runs finished with other settings are reused.

## Data

```
data/
  MHIST/annotations.csv, MHIST/images/*.png      # MHIST: request access at https://bmirds.github.io/MHIST/
  colon_4_class/<adenomatous|cancer|inflamed|normal>/   # CRC: available from the corresponding author on request
```

## Setup

Python 3.11 and an NVIDIA GPU with CUDA 12.8. The versions below are the ones used for the paper; they are also pinned in `requirements.txt` in the repository root.

| Package | Version |
|---|---|
| torch | 2.11.0 (CUDA 12.8 build; install first) |
| torchvision | 0.26.0 |
| timm | 1.0.28 |
| numpy | 2.0.1 |
| pandas | 3.0.5 |
| scipy | 1.17.1 |
| scikit-learn | 1.9.0 |
| matplotlib | 3.11.1 |
| pillow | 11.1.0 |
| tqdm | 4.70.0 |
| python-docx | 1.2.0 (tables notebook only) |
| notebook | 7.5.7 |
| conch | from https://github.com/Mahmoodlab/CONCH (`CONCH_Features.ipynb` only) |

```
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
jupyter notebook
```

## Paths

All folders are set at the top of Cell 1 (Cell 0 in `MHIST_Ordering_NoPacing.ipynb`).

- `CRC_CL_Nested.ipynb` keeps the local paths and the outputs of our run. Change `DATA_DIR`, `SWIN_WEIGHTS`, `CONCH_EMB_DIR` and `REPORT_DIR` to your own folders.
- `MHIST_Ordering_NoPacing.ipynb`: `MAIN_DIR` must point to the output folder of step 2.

## Running a smaller experiment

All settings below are in Cell 1 of `MHIST_CL_Nested.ipynb` and `CRC_CL_Nested.ipynb`.

**Training set sizes.** `DATA_FRACTIONS = [1.00, 0.50, 0.25, 0.10]`. Keep only the sizes you need, for example `[1.00]` for the full training set only or `[1.00, 0.25]`. The reduced training sets are fixed by the seed and fold, so a size gives the same subset whichever other sizes are in the list, and sizes can be added later.

**Seeds and folds.** `SEEDS = [42, 43, 44]` and `N_SPLITS = 5`. Use one seed, for example `[42]`, for a quick run.

**Pacing functions.** `PACINGS = ['linear', 'sqrt', 'step']`. Use `['linear']` to run linear pacing only.

**One hardness score or a few strategies.** Add these two lines at the end of Cell 1 and list the strategies to run:

```python
KEEP = ['Random', 'Boundary_E2H_strat']
STRATEGIES = {k: v for k, v in STRATEGIES.items() if k in KEEP}
```

Strategy names are `<score>_<order>`, with `@sqrt` or `@step` added for those pacing functions (for example `Loss_H2E@sqrt`), plus `Random` and `Full` (all data every epoch). Scores: `Loss`, `Boundary`, `Centroid`, `CONCH_Loss`, `CONCH_Boundary`, `CONCH_Centroid`, and `Annot` on MHIST. The nested hardness scoring still computes all scores, because they come from the same scoring models.

**Class-stratified or global order.** The orders are set in `ORDERS`; the second value in each entry selects the ranking:

```python
ORDERS = {'E2H_strat': ('e2h', True),    # easy-to-hard, ranked within each class
          'H2E':       ('h2e', False),   # hard-to-easy, all patches ranked together
          'E2H':       ('e2h', False),   # easy-to-hard, all patches ranked together
          'H2E_strat': ('h2e', True)}    # hard-to-easy, ranked within each class
```

`True` = class-stratified, `False` = global. Keep the names as above, because the names are used to save the runs and to build the tables. The random order is always global.

**Other notebooks.** In `MHIST_Confirmatory_20seeds.ipynb`, set `SEEDS` (default `range(1000, 1020)`) and `STRATEGIES` (default `['Random', 'Boundary_E2H_strat']`). In `MHIST_Ordering_NoPacing.ipynb`, remove the entries you do not need from `STRATEGIES` in Cell 1.

## Tables

`Tables_Paper_Supplementary.ipynb` writes Tables 3–7 and S1–S9 (CSV and one Word file) from whatever runs are present; a table whose runs are missing is skipped. The class-stratified H2E rows of Table S9 need `'H2E_strat': ('h2e', True)` added to `ORDERS` in `MHIST_CL_Nested.ipynb` (see above). Table S10 is printed by Cells 7 and 8 of `MHIST_Ordering_NoPacing.ipynb`, and Table S11 by the hardness diagnostics cell of `MHIST_CL_Nested.ipynb`.
