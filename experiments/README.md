# Final hybrid training and result analysis

Uses the data loaders (`src/dataset.py`), the CNN and training loop (`src/model.py`, `src/train_utils.py`)
and the GA search results (`results/ga_seed*/best_config.json`).

1. `train_final_hybrid.py --seed N` trains the GA's best configuration for seed N exactly like the baseline
   (same split, training loop, 20 epochs, test set used once) and saves `results/hybrid_ga_seedN/`
   (config.json, history.csv, curves.png, metrics.json). A GPU is needed.
2. `analyze_results.py` (no GPU) writes `results/final_analysis/`:
   - `final_comparison_per_seed.csv`, `final_comparison_mean_std.csv`, `per_class_f1_mean_std.csv` – baseline vs hybrid on the test set
   - `ga_vs_random_equal_budget.csv` – GA vs random search at the same number of fitness evaluations
   - `sensitivity_generations.csv/.png` – best fitness vs number of GA generations (3 seeds)
   - `sensitivity_population_seed1.csv` – population size 6 vs 10 (seed 1)
   - `all_results.json` – everything above plus software/hardware details

Run from the repository root (or use `final_training_colab.ipynb` on Colab):
```
python experiments/train_final_hybrid.py --seed 1
python experiments/train_final_hybrid.py --seed 2
python experiments/train_final_hybrid.py --seed 3
python experiments/analyze_results.py
```
