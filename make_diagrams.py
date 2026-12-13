from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path("results/summary"); OUT.mkdir(parents=True, exist_ok=True)
C = dict(data="#e0f2fe", split="#ede9fe", prep="#fef9c3", base="#e5e7eb", ga="#dbeafe", rnd="#ffedd5",
         ev="#dcfce7", edge="#374151", ga_edge="#2563eb", rnd_edge="#d97706")

def box(ax, x, y, w, h, text, fc, ec="#374151", fs=8, bold_first=True, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.012", fc=fc, ec=ec, lw=lw))
    lines = text.split("\n")
    n = len(lines)
    for i, ln in enumerate(lines):
        ax.text(x + w / 2, y + h - (i + 0.75) * h / (n + 0.5), ln, ha="center", va="center", fontsize=fs,
                fontweight="bold" if (i == 0 and bold_first) else "normal", color="#111827")

def arrow(ax, x1, y1, x2, y2, color="#374151", style="-|>", ls="-", rad=0.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=1.4, ls=ls, connectionstyle=f"arc3,rad={rad}"))

def pipeline():
    fig, ax = plt.subplots(figsize=(17, 8.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.975, "Pipeline: Alzheimer MRI classification - baseline CNN vs CNN + Genetic Algorithm (GA) vs random search",
            ha="center", fontsize=13, fontweight="bold")

    box(ax, 0.01, 0.56, 0.13, 0.30,
        "1. Dataset (Kaggle)\nAugmented Alzheimer MRI\n6,400 original images\n33,984 pre-augmented copies\n4 classes: Non / VeryMild /\nMild / Moderate Demented", C["data"], fs=8)

    box(ax, 0.165, 0.56, 0.17, 0.30,
        "2. Leakage-free split\nResNet-18 embeddings match each\naugmented copy to its original\n(cosine sim >= 0.80, same class)\nSplit ORIGINALS 70/15/15 (stratified)\ncopies inherit parent's split,\nkept ONLY in train", C["split"], fs=7.6)

    box(ax, 0.36, 0.56, 0.15, 0.30,
        "3. Data + preprocessing\ntrain: 4,480 orig + 23,586 aug\nval: 960 orig   test: 960 orig\nResize 128x128, normalise\n(mean=std=0.5)\ntrain only: rot +-10 deg,\nshift 5 %, brightness/contrast", C["prep"], fs=7.6)
    for x1, x2 in [(0.14, 0.165), (0.335, 0.36)]:
        arrow(ax, x1, 0.71, x2, 0.71)

    bx, bw = 0.545, 0.275
    ax.text(bx + bw / 2, 0.915, "Three model branches (identical split, epochs and test protocol)", ha="center", fontsize=9, style="italic")
    box(ax, bx, 0.70, bw, 0.18,
        "A. BASELINE  SimpleCNN (hand-designed)\n4 x [Conv3x3 - BN - ReLU - MaxPool]  32-64-128-256\nGlobalAvgPool - FC128 - Dropout 0.3 - FC4   (422,788 params)\nAdam lr 1e-3, wd 1e-4, batch 64, 20 epochs", C["base"], fs=7.6)
    box(ax, bx, 0.42, bw, 0.25,
        "B. HYBRID  CNN + GA  (notebooks/ga_optimizer.ipynb)\nGA searches 9 genes: n_blocks, base_filters, kernel, FC size,\ndropout, log10 lr, log10 wd, batch size, optimizer\nfitness = proxy val macro-F1 (4 epochs, 25 % of train)\n               - 0.02 x params / max_params\npop. 10, tournament k=3, elitism 2, uniform crossover 0.8,\nmutation 0.15/gene; stop: 10 gen | 80 evals | patience 3\n-> best chromosome -> SimpleCNN retrained 20 epochs", C["ga"], ec=C["ga_edge"], fs=7.4, lw=1.8)
    box(ax, bx, 0.17, bw, 0.22,
        "C. CONTROL  CNN + random search\nsame search space, same proxy fitness,\nsame budget (80 evaluations, same first individual)\n-> compared with the GA at the search stage\n(validation data only)", C["rnd"], ec=C["rnd_edge"], fs=7.6, lw=1.8)
    ax.plot([0.51, 0.527], [0.71, 0.71], color=C["edge"], lw=1.4)
    ax.plot([0.527, 0.527], [0.28, 0.79], color=C["edge"], lw=1.4)
    for y in (0.79, 0.54, 0.28):
        arrow(ax, 0.527, y, bx, y)

    box(ax, 0.845, 0.17, 0.145, 0.71,
        "5. Evaluation\n(test set, used ONCE)\n\n3 training seeds (1,2,3)\nmean +- std\n\nAccuracy\nMacro-F1\nMacro precision / recall\nPer-class P / R / F1\nConfusion matrix\n\nTraining + validation\nloss curves\nFitness convergence\n\nParameters, MACs,\ninference latency\nTOTAL compute cost\n(search + training)\n\nGA vs random search\nSensitivity analysis", C["ev"], fs=7.8)
    for y in (0.79, 0.54, 0.28):
        arrow(ax, bx + bw, y, 0.845, y)

    ax.text(0.5, 0.115, "Search stage uses ONLY train/val data (proxy fitness). The test set is never loaded by the search.\n"
            "Final stage retrains the GA-selected configuration with the same protocol as the baseline "
            "(same split file, 20 epochs, best-validation-accuracy weights) and evaluates on the test set once.",
            ha="center", va="center", fontsize=8.5, style="italic", color="#374151")
    ax.text(0.01, 0.03, "Files:  src/make_splits.py -> src/train_baseline.py | notebooks/ga_optimizer.ipynb -> src/train_final.py -> "
            "src/benchmark_models.py -> src/evaluate_all.py", fontsize=8, color="#6b7280")
    for ext in ("png", "pdf"):
        plt.savefig(OUT / f"pipeline_diagram.{ext}", dpi=250, bbox_inches="tight")
    plt.close(); print("saved pipeline_diagram")

def ga_loop():
    fig, ax = plt.subplots(figsize=(15, 6.8))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.965, "How the Genetic Algorithm interacts with the CNN", ha="center", fontsize=13, fontweight="bold")

    box(ax, 0.01, 0.52, 0.20, 0.36,
        "Chromosome (9 genes)\nn_blocks {2,3,4,5}\nbase_filters {16,32,64}\nkernel {3,5}\nFC size {64,128,256,512}\ndropout [0, 0.5]\nlog10 lr [-4, -2]   log10 wd [-6, -3]\nbatch size {32,64,128}\noptimizer {adam, sgd}", C["data"], fs=7.8)
    box(ax, 0.01, 0.20, 0.20, 0.25,
        "Initial population (10)\n1 x the hand-designed baseline\n+ 9 random chromosomes\n(random search starts from the\nsame first population)", C["split"], fs=7.8)
    arrow(ax, 0.11, 0.52, 0.11, 0.45)

    box(ax, 0.26, 0.45, 0.25, 0.43,
        "Fitness evaluation (the CNN is the 'oracle')\n1. decode genes -> SimpleCNN(channels, kernel,\n    dropout, fc) + optimizer(lr, wd, batch)\n2. train 4 epochs on 25 % of the train split\n3. score on the validation split only\nfitness = val macro-F1\n              - 0.02 x params / max_params\nFitness cache: a repeated chromosome is not retrained", C["ga"], ec=C["ga_edge"], fs=7.8, lw=1.8)
    arrow(ax, 0.21, 0.32, 0.26, 0.55)

    box(ax, 0.56, 0.45, 0.20, 0.43,
        "Variation operators\nElitism: copy best 2 unchanged\nTournament selection (k = 3)\nUniform crossover (p = 0.8)\nMutation (p = 0.15 per gene):\n  categorical -> pick another value\n  continuous -> Gaussian step,\n  clipped to the range\nDuplicates are rejected", C["prep"], fs=7.8)
    arrow(ax, 0.51, 0.66, 0.56, 0.66)

    box(ax, 0.56, 0.12, 0.20, 0.25,
        "New generation (10)\n2 elites + 8 children\n-> evaluated, logged\n(best / mean / std fitness,\nevaluations, cache hits, time)", C["base"], fs=7.8)
    arrow(ax, 0.66, 0.45, 0.66, 0.37)
    arrow(ax, 0.56, 0.245, 0.385, 0.45, rad=-0.15)
    ax.text(0.455, 0.27, "repeat", fontsize=8.5, style="italic")

    box(ax, 0.81, 0.45, 0.18, 0.43,
        "Stopping criteria\nany of:\n- 10 generations\n- 80 unique fitness\n  evaluations (budget)\n- 3 generations without\n  improvement (patience)", C["rnd"], ec=C["rnd_edge"], fs=7.8)
    arrow(ax, 0.76, 0.245, 0.88, 0.45, rad=0.2)
    box(ax, 0.81, 0.12, 0.18, 0.25,
        "Output\nbest chromosome\n-> best_config.json\n-> retrain 20 epochs\n-> test evaluation", C["ev"], fs=7.8)
    arrow(ax, 0.90, 0.45, 0.90, 0.37)

    ax.text(0.5, 0.04, "Role of the GA: it designs the architecture (depth, width, kernel, FC size, dropout) AND the training "
            "hyper-parameters (lr, weight decay, batch size, optimizer) of the CNN jointly.",
            ha="center", fontsize=9, style="italic", color="#374151")
    for ext in ("png", "pdf"):
        plt.savefig(OUT / f"ga_loop_diagram.{ext}", dpi=250, bbox_inches="tight")
    plt.close(); print("saved ga_loop_diagram")

if __name__ == "__main__":
    pipeline(); ga_loop()
