"""Student 5: combines all results into tables (CSV/JSON). No GPU needed.
  1) baseline vs CNN+GA hybrid on the test set: per seed, and mean +- std over seeds
  2) GA vs random search at the same number of fitness evaluations
  3) sensitivity analysis: number of GA generations (all 3 seeds) and population size (seed 1)
From the repo root:  python experiments/analyze_results.py"""
import glob, json, os, platform
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results/student5"
SEEDS = [1, 2, 3]
os.makedirs(OUT, exist_ok=True)


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def mean_std(df, cols):
    g = df.groupby("model")[cols].agg(["mean", "std"])
    return pd.DataFrame({c: g[c]["mean"].map("{:.4f}".format) + " ± " + g[c]["std"].map("{:.4f}".format)
                         for c in cols})


# ---------- 1) baseline vs hybrid on the test set ----------
rows = []
for model in ["baseline", "hybrid_ga"]:
    for s in SEEDS:
        m = load(f"results/{model}_seed{s}/metrics.json")
        if m is None:
            print(f"missing: results/{model}_seed{s}/metrics.json")
            continue
        search_min = load(f"results/ga_seed{s}/summary.json")["search_compute_min"] if model == "hybrid_ga" else 0.0
        train_min = m["train_time_s"] / 60
        rows.append({"model": model, "seed": s, "test_acc": m["test_acc"], "macro_f1": m["macro_f1"],
                     "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
                     "params": m["params"], "infer_ms_per_img": 1000 * m["infer_s_per_img"],
                     "final_train_min": train_min, "search_min": search_min,
                     "total_compute_min": train_min + search_min,
                     **{f"f1_{c}": v for c, v in m["per_class_f1"].items()}})
final = pd.DataFrame(rows)
final.to_csv(f"{OUT}/final_comparison_per_seed.csv", index=False)
cols = ["test_acc", "macro_f1", "macro_precision", "macro_recall", "params",
        "infer_ms_per_img", "final_train_min", "search_min", "total_compute_min"]
summary = mean_std(final, cols)
summary.to_csv(f"{OUT}/final_comparison_mean_std.csv")
per_class = mean_std(final, [c for c in final.columns if c.startswith("f1_")])
per_class.to_csv(f"{OUT}/per_class_f1_mean_std.csv")
print("=== baseline vs hybrid (test set, mean ± std over seeds) ===")
print(summary[["test_acc", "macro_f1", "params", "total_compute_min"]].to_string())

# ---------- 2) GA vs random search at the same number of evaluations ----------
eq = []
for s in SEEDS:
    ga = pd.read_csv(f"results/ga_seed{s}/evaluations.csv")
    rs = pd.read_csv(f"results/random_seed{s}/evaluations.csv")
    n = min(len(ga), len(rs))          # the GA may stop early (patience), so compare at its budget
    eq.append({"seed": s, "evaluations_compared": n,
               "ga_best_fitness": ga.fitness.iloc[:n].max(), "random_best_fitness": rs.fitness.iloc[:n].max(),
               "ga_evaluations_used": len(ga), "random_evaluations_used": len(rs)})
eq = pd.DataFrame(eq)
eq.to_csv(f"{OUT}/ga_vs_random_equal_budget.csv", index=False)
print("\n=== GA vs random search at the same number of evaluations ===")
print(eq.round(4).to_string(index=False))

# ---------- 3a) sensitivity: number of GA generations (from Student 4's logs) ----------
curves = []
for s in SEEDS:
    log = pd.read_csv(f"results/ga_seed{s}/ga_log.csv").set_index("generation")
    max_gen = load(f"results/ga_seed{s}/summary.json")["settings"]["MAX_GENERATIONS"]
    # a run that stopped early (no improvement) keeps its best value for the remaining generations
    curves.append(log.best_fitness.reindex(range(max_gen + 1)).ffill().rename(f"seed{s}"))
gens = pd.concat(curves, axis=1)
gens["mean"], gens["std"] = gens.mean(axis=1), gens.std(axis=1)
gens.to_csv(f"{OUT}/sensitivity_generations.csv")
plt.figure(figsize=(6, 4))
plt.errorbar(gens.index, gens["mean"], yerr=gens["std"], marker="o", capsize=3)
plt.xlabel("number of GA generations"); plt.ylabel("best fitness so far (mean ± std, 3 seeds)")
plt.tight_layout(); plt.savefig(f"{OUT}/sensitivity_generations.png", dpi=150); plt.close()
print("\n=== sensitivity: best fitness after each generation (mean over seeds) ===")
print(gens[["mean", "std"]].round(4).T.to_string())

# ---------- 3b) sensitivity: population size (seed 1 only, the runs that exist) ----------
pop = []
for folder in ["ga_pop6_seed1", "ga_seed1"]:
    sm = load(f"results/{folder}/summary.json")
    pop.append({"run": folder, "pop_size": sm["settings"]["POP_SIZE"], "seed": sm["seed"],
                "best_fitness": sm["best_proxy_fitness"], "evaluations": sm["n_evaluations"],
                "search_min": sm["search_compute_min"], "stop_reason": sm["stop_reason"]})
pop = pd.DataFrame(pop)
pop.to_csv(f"{OUT}/sensitivity_population_seed1.csv", index=False)
print("\n=== sensitivity: population size (seed 1) ===")
print(pop.round(4).to_string(index=False))

# ---------- everything in one JSON + software/hardware for section 4.2 ----------
hyb_cfg = [load(f"results/hybrid_ga_seed{s}/config.json") for s in SEEDS]
env = {"analysis_machine": {"python": platform.python_version(), "os": platform.platform(),
                            "numpy": np.__version__, "pandas": pd.__version__},
       "final_training": [{k: c.get(k) for k in ["seed", "device", "gpu", "python", "torch", "epochs"]}
                          for c in hyb_cfg if c],
       "ga_search_settings": load("results/ga_seed1/summary.json")["settings"]}
json.dump({"final_per_seed": final.to_dict("records"), "ga_vs_random_equal_budget": eq.to_dict("records"),
           "sensitivity_generations": gens.reset_index().to_dict("records"),
           "sensitivity_population_seed1": pop.to_dict("records"), "environment": env},
          open(f"{OUT}/all_results.json", "w"), indent=2, default=float)
print(f"\nSaved in {OUT}/")
