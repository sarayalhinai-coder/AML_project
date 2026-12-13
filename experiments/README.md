# Final hybrid training and result analysis

This code uses the data loaders (`src/dataset.py`), the CNN and training loop (`src/model.py`, `src/train_utils.py`) and the GA search results (`results/ga_seed*/best_config.json`).

1. `train_final_hybrid.py --seed N` re-trains the best GA individual (for seed N) in the same way as the baseline (same split, training loop and 20 epochs, with the test data used once). Results are saved in `results/hybrid_ga_seedN/`. A graphics card is required.
2. `analyze_results.py` (no graphics card required) saves the following in `results/final_analysis/`:
   - `final_comparison_per_seed.csv`, `final_comparison_mean_std.csv`, `per_class_f1_mean_std.csv`: baseline vs hybrid on the test data
   - `ga_vs_random_equal_budget.csv`: GA vs random search for the same number of fitness evaluations
   - `sensitivity_generations.csv/.png`: best fitness vs number of GA generations (3 seeds)
   - `sensitivity_population_seed1.csv`: population size 6 vs 10 (seed 1)
   - `all_results.json`: all of the above, plus software and hardware details

Run from the repository root (or use `final_training_colab.ipynb` within Google Colab):

```
python experiments/train_final_hybrid.py --seed 1
python experiments/train_final_hybrid.py --seed 2
python experiments/train_final_hybrid.py --seed 3
python experiments/analyze_results.py
```
