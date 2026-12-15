# AML project - CNN + Genetic Algorithm for Alzheimer MRI classification


We started the project by classifying the brain MRI slices into four dementia stages (NonDemented, VeryMildDemented, MildDemented, ModerateDemented). Then we compared three models using an identical data split and the same test protocol:

**The baseline CNN model:** a hand-designed `SimpleCNN` (4 conv blocks 32-64-128-256, FC 128, dropout 0.3, Adam 1e-3, 20 epochs; 422,788 parameters).

**The GA hybrid (CNN + Genetic Algorithm):** a GA evolves the architecture (depth, width, kernel, FC size, dropout) and the training hyper-parameters (lr, weight decay, batch size, optimizer) of the same CNN family; the best chromosome is retrained with the baseline protocol.

**The random-search control:** same search space, same proxy fitness, same budget (80 evaluations); compared with the GA at the search stage (validation data). Its best configurations were not retrained for the test set.


Architecture / pipeline diagrams: `results/summary/pipeline_diagram.png` and `results/summary/ga_loop_diagram.png`
(generate with `python src/make_diagrams.py`).


## Dataset
[Augmented Alzheimer MRI Dataset](https://www.kaggle.com/datasets/uraninjo/augmented-alzheimer-mri-dataset) (Kaggle, free account /
`kagglehub` download with no special access conditions): 6,400 original images + 33,984 pre-augmented copies, 4 classes.

| Class | Original | Augmented |
|---|---|---|
| NonDemented | 3,200 | 9,600 |
| VeryMildDemented | 2,240 | 8,960 |
| MildDemented | 896 | 8,960 |
| ModerateDemented | 64 | 6,464 |

**Leakage-free split** (`src/make_splits.py`, seed 42, already committed as `splits/split_seed42.csv`): The dataset does not tell us which augmented image came from which original image, so we used a ResNet-18 to compare every augmented image with the original images of the same class, and we linked it to the most similar one (similarity of 0.80 or higher).

After that we divided only the 6,400 original images into three groups:

* training set (70 %): to teach the model
* validation set (15 %): to check how well the model is learning
* test set (15 %): to test the model at the end

Every augmented image then followed its original image. Copies of training originals were kept for training, and copies of validation or test originals were discarded, so no copy of a held-out image can leak into the training set. The final numbers of images are: train 28,066 (4,480 original + 23,586 augmented), validation 960 (originals only) and test 960 (originals only).

To make sure that no group was mixed between training, validation and testing, we ran `python src/check_pairs.py`.

A limitation is that the dataset has no patient identifier, so two images of the same patient may end up in different splits.

## Repository layout

```
src/              data prep, baseline, final training of searched configs, evaluation, diagrams, verification
notebooks/        ga_optimizer.ipynb  - GA and random search (Google Colab)
splits/           all_images.csv, augmented_matches.csv, split_seed42.csv  (fixed partition used by every model)
results/          one folder per run (metrics.json, history.csv, curves, best_config.json, ...)
results/summary/  tables (csv + summary.md) and figures produced by src/evaluate_all.py
experiments/      final GA-hybrid training + analysis scripts and notebook (results/final_analysis/)
```

## Setup

```bash
git clone https://github.com/sarayalhinai-coder/AML_project.git && cd AML_project
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install kagglehub                                    # only needed to download the dataset
```

Download the data so that `data/OriginalDataset/<class>/` and `data/AugmentedAlzheimerDataset/<class>/` exist
(`notebooks/ga_optimizer.ipynb`, cell 4, does this with `kagglehub` and creates the two symlinks).

**Software used for the saved results.** `requirements.txt` pins the local environment (torch 2.15.0, torchvision 0.29.2,
numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, matplotlib 3.11.2). The GA / random-search runs were executed on **Google Colab,
Tesla T4**, with torch 2.14.1+cu130 (recorded in each `results/*_seed*/summary.json`). Python 3.10+ recommended.

## Reproducing everything

All commands are run from the repository root. Wall-times are for a Colab T4.

| Step | Command | Time |
|---|---|---|
| 1. (optional) rebuild image list and split | `python src/data_audit.py && python src/make_splits.py && python src/check_pairs.py` | minutes |
| 2. Baseline, 3 seeds | `for s in 1 2 3; do python src/train_baseline.py --seed $s; done` | ~27 min each |
| 3. GA search, 3 seeds | notebook: set `MODE="ga"`, `SEED=1/2/3`, `RUN_DIR=.../ga_seed<SEED>` and run all cells | 17-62 min each |
| 4. Random search, 3 seeds | notebook: `MODE="random"`, `SEED=1/2/3`, `RUN_DIR=.../random_seed<SEED>` | 62-68 min each |
| 5. Sensitivity run | notebook: `MODE="ga"`, `SEED=1`, `POP_SIZE=6`, `RUN_DIR=.../ga_pop6_seed1` | 25 min |
| 6. Final training of the GA configuration | `for s in 1 2 3; do python experiments/train_final_hybrid.py --seed $s; done` (equivalent: `python src/train_final.py --mode ga --seed $s`; add `--mode random` to also retrain the random-search configurations - optional, not done) | ~25-30 min each |
| 7. Complexity benchmark | `python src/benchmark_models.py` | seconds |
| 8. Tables + figures | `python src/evaluate_all.py` | seconds |
| 9. Diagrams | `python src/make_diagrams.py` | seconds |
| 10. Verification | `python src/verify_reproducibility.py` | seconds |

The notebook writes to Google Drive (`/content/drive/MyDrive/aml_results/...`); copy those folders into `results/` before steps 6-8.
Steps 8-10 need only numpy / pandas / matplotlib and the files already committed in `results/` and `splits/`.

## Seeds and settings

| Item | Value |
|---|---|
| Data split | seed 42 (fixed, shared by all models) |
| Training seeds (baseline and final hybrids) | 1, 2, 3 (`random`, `numpy`, `torch`, `torch.cuda`, DataLoader generator) |
| Search seeds (GA and random) | 1, 2, 3 (`random.Random(SEED)`, `torch.manual_seed(SEED)`); proxy subset sampled with `random_state=42` |
| Image size / normalisation | 128 x 128, mean = std = 0.5 |
| Train-only augmentation | rotation +-10 deg, translation 5 %, brightness/contrast 0.1 |
| GA | population 10, 10 generations, budget 80 unique evaluations, patience 3, elitism 2, tournament k = 3, uniform crossover 0.8, mutation 0.15 per gene |
| Fitness (proxy) | validation macro-F1 after 4 epochs on 25 % of train - 0.02 x params / max_params |
| Final training | 20 epochs, weights of the best validation accuracy epoch restored, test set evaluated once |

**Determinism**

To keep the results as consistent as possible we used fixed seeds, because they control the model initialization, the order of the training images and the random choices made by the GA. Still, we cannot say that the results are the same every time, because some GPU operations (cuDNN kernels) are not fully deterministic. For example, when we ran the baseline chromosome 3 times with the same seed we got proxy fitness values of 0.481, 0.370 and 0.345. Running the code again should give similar results, but with small differences each time.

The script `python src/verify_reproducibility.py` checks the saved split, metrics and parameter counts without retraining. With `--rerun 1` it also retrains the baseline for seed 1 and compares the result with the saved one; we did not run this option.

## Results

All numbers are mean +- sample std over seeds 1-3 on the 960-image test set. Full tables: `results/summary/summary.md`.

| Model | Accuracy | Macro-F1 | Parameters | Total compute (min) |
|---|---|---|---|---|
| Baseline CNN | 0.852 +- 0.055 | 0.850 +- 0.070 | 422,788 | 27.2 +- 1.2 |
| GA hybrid | 0.976 +- 0.011 | 0.982 +- 0.006 | 2,253,551 (1.15 M - 4.39 M) | 66.5 +- 24.0 (search 39.6 + training 26.8) |

Search stage (validation only, proxy fitness): GA reached best fitness 0.689 +- 0.075 with 55.7 +- 23.5 evaluations / 39.6 +- 22.4 min;
random search reached 0.729 +- 0.078 with 80 evaluations / 65.4 +- 3.1 min.

## Notes and known caveats

* `src/config.py` and `src/make_index.py` are early helper scripts and are not used by the final pipeline. `src/check_matches.py` draws the similarity histogram of the augmented-to-original matches, and `src/check_paths.py` and `src/test_dataloader.py` are optional sanity checks (that all images in the split exist, and that the data loader returns the expected batches).
* The folder `results/summary/` (summary tables, charts and the two diagrams) is not stored in the repository. It is created when you run `python src/evaluate_all.py` (tables and charts) and `python src/make_diagrams.py` (`pipeline_diagram.png` and `ga_loop_diagram.png`), so the links to these files in this README only work after running these two scripts. The result folders of the individual runs (`results/baseline_seed*`, `results/ga_seed*`, `results/hybrid_ga_seed*`) are already in the repository.
* `.gitignore` excludes `data/` and `*.pt`, so model checkpoints are not versioned; metrics, histories and curves are.
* The test set contains only 9 ModerateDemented images - per-class numbers for that class are very coarse.
