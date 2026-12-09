"""Draw the plots of the final presentation.

Numbers come from the final paper (balanced run) and from
data/05_evaluation/stratified_balanced. Each figure is drawn at the size it has
on the slide, so font sizes are real point sizes.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "img"
EVAL = ROOT / "data" / "05_evaluation" / "stratified_balanced"

NAVY = "#003056"
BLUE = "#5B84B1"
LIGHT = "#C9D6E3"
RED = "#C0392B"
GREY = "#9AA5B1"
DARK = "#333F48"
PANEL = "#EEF2F6"   # the pale panels of the slides (PALE in build_deck.py)

plt.rcParams.update({
    "font.family": "Calibri",
    "font.size": 16,
    "axes.edgecolor": GREY,
    "axes.labelcolor": DARK,
    "xtick.color": DARK,
    "ytick.color": DARK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 220,
    "savefig.transparent": True,
})


def save(fig, name):
    """Save a figure into img/ and close it."""
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("wrote", name)


def when_blunder():
    """Slide 3: blunder rate in three pairs of situations."""
    pairs = [
        ("Rating", ["below\n1,200", "2,000\nand up"], [7.8, 3.9]),
        ("Time left", ["under 5 %\nof clock", "over 50 %\nof clock"], [8.0, 4.8]),
        ("Opponent's last move", ["lost over\n20 points", "otherwise"], [27.9, 4.4]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.6), sharey=True)
    for ax, (title, labels, values) in zip(axes, pairs):
        colors = [RED if title.startswith("Opp") else NAVY, LIGHT]
        bars = ax.bar(labels, values, color=colors, width=0.65)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f} %",
                    ha="center", fontsize=17, fontweight="bold", color=DARK)
        ax.axhline(5.51, color=GREY, ls="--", lw=1.2)
        ax.set_title(title, fontsize=17, color=NAVY, fontweight="bold")
        ax.tick_params(axis="x", labelsize=14, length=0)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[0].text(-0.42, 25, "- - average 5.5 %", fontsize=13, color=GREY)
    axes[0].set_ylim(0, 31)
    fig.tight_layout(w_pad=0.6)
    save(fig, "when_blunder")


MINING = ROOT / "data" / "04_data_mining"


def strata():
    """Slide 5: share of the month's complete games in each of the 28 groups."""
    groups = pd.read_csv(ROOT / "data" / "01_selection" / "september" / "groups.csv")
    speeds = ["bullet", "blitz", "rapid", "classical"]
    bands = ["<750", "750-1000", "1000-1250", "1250-1500", "1500-1750", "1750-2000", "2000+"]
    grid = groups.pivot(index="speed", columns="mean_elo", values="share").loc[speeds, bands] * 100
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    ax.imshow(grid.values, cmap="Blues", aspect="auto", vmin=0, vmax=12)
    for i in range(len(speeds)):
        for j in range(len(bands)):
            value = grid.values[i, j]
            label = "<0.1" if value < 0.1 else f"{value:.1f}"
            ax.text(j, i, label, ha="center", va="center", fontsize=12,
                    color="white" if value > 6 else DARK)
    ax.set_xticks(range(len(bands)), [b.replace("-", "–") for b in bands], fontsize=12, rotation=30, ha="right")
    ax.set_yticks(range(len(speeds)), speeds, fontsize=13)
    ax.tick_params(length=0)
    for side in ["left", "bottom"]:
        ax.spines[side].set_visible(False)
    ax.set_xlabel("mean rating of the two players", fontsize=13)
    save(fig, "strata")


def learning_curves():
    """Data Mining: validation PR-AUC against the number of training moves."""
    lines = [("xgboost", "XGBoost", NAVY, 2.8, 0.005), ("gradient_boosting", "gradient boosting", BLUE, 1.6, -0.004),
             ("random_forest", "random forest", BLUE, 1.6, 0.002), ("neural_network", "neural network", BLUE, 1.6, -0.003),
             ("logistic_regression", "logistic regression", RED, 2.8, 0.005),
             ("svm", "linear SVM", "#E39A92", 1.6, -0.005), ("naive_bayes", "naive Bayes", "#E39A92", 1.6, 0)]
    fig, ax = plt.subplots(figsize=(5.3, 3.4))
    for name, label, color, width, shift in lines:
        curve = pd.read_csv(MINING / "stratified_balanced" / "learning_curves" / f"{name}_engine.csv")
        x = curve["moves"] / 1e6
        ax.plot(x, curve["pr_auc_valid"], color=color, lw=width, marker="o", ms=4)
        ax.text(x.iloc[-1] * 1.12, curve["pr_auc_valid"].iloc[-1] + shift, label, va="center", fontsize=12,
                color=color)
    ax.set_xscale("log")
    ax.set_xticks([0.25, 0.5, 1, 2, 5], ["0.25", "0.5", "1", "2", "5"])
    ax.set_xlim(0.2, 20)
    ax.set_xlabel("training moves (millions)", fontsize=13)
    ax.set_ylabel("validation PR-AUC", fontsize=13)
    save(fig, "learning_curves")


def variants():
    """Data Mining: what the wider searches added (test PR-AUC)."""
    rows = [("Logistic regression", "splines + products", 0.235, 0.269),
            ("Linear SVM", "random RBF features", 0.232, 0.249),
            ("Random forest", "wider search", 0.288, 0.295),
            ("Neural network", "learning rate drops when stuck", 0.284, 0.295)]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for i, (name, how, before, after) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.annotate("", xy=(after, y), xytext=(before, y),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=2.2, mutation_scale=16))
        ax.scatter([before], [y], s=70, color=GREY, zorder=3)
        ax.text(before - 0.003, y, f"{before:.3f}", ha="right", va="center", fontsize=12, color=GREY)
        ax.text(after + 0.003, y, f"{after:.3f}", ha="left", va="center", fontsize=13, color=NAVY,
                fontweight="bold")
        ax.text(0.218, y + 0.32, f"{name}: {how}", fontsize=12, color=DARK)
    ax.set_xlim(0.218, 0.312)
    ax.set_ylim(-0.5, len(rows) - 0.35)
    ax.set_yticks([])
    ax.set_xlabel("test PR-AUC", fontsize=13)
    ax.spines["left"].set_visible(False)
    save(fig, "variants")


def tuning():
    """Data Mining: the 30 Optuna trials of XGBoost."""
    trials = pd.read_csv(MINING / "stratified" / "xgboost" / "engine_tuned" / "tuning.csv")
    best = trials["log_loss"].cummin()
    fig, ax = plt.subplots(figsize=(4.9, 3.1))
    ax.scatter(trials["trial"] + 1, trials["log_loss"], s=36, color=BLUE, zorder=3, label="trial")
    ax.step(trials["trial"] + 1, best, where="post", color=NAVY, lw=2.4, label="best so far")
    ax.set_xlabel("trial", fontsize=13)
    ax.set_ylabel("validation log loss", fontsize=13)
    ax.set_xticks([1, 10, 20, 30])
    ax.legend(fontsize=12, frameon=False, loc="upper right")
    save(fig, "tuning")


def stack():
    """Data Mining: the weights of the stack's members."""
    members = [("XGBoost", 1.136), ("random forest", 0.089), ("neural network", 0.049),
               ("gradient boosting", -0.246)]
    fig, ax = plt.subplots(figsize=(4.3, 2.0))
    names = [m[0] for m in members][::-1]
    weights = [m[1] for m in members][::-1]
    ax.barh(names, weights, color=[RED if w < 0 else NAVY for w in weights], height=0.6)
    for i, w in enumerate(weights):
        ax.text(w + (0.03 if w >= 0 else -0.03), i, f"{w:+.2f}", va="center",
                ha="left" if w >= 0 else "right", fontsize=12, color=DARK)
    ax.axvline(0, color=GREY, lw=1)
    ax.set_xlim(-0.55, 1.45)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=13)
    save(fig, "stack")


def balanced_vs_stratified():
    """Evaluation: test PR-AUC of all 32 models, trained on balanced or stratified games."""
    folder = ROOT / "data" / "05_evaluation" / "stratified_balanced"
    balanced = pd.read_csv(folder / "results.csv")
    balanced = balanced[balanced["part"] == "test"].drop_duplicates("run").set_index("run")
    stratified = pd.read_csv(folder / "with_stratified" / "results.csv")
    stratified = stratified[(stratified["part"] == "test") & stratified["run"].str.startswith("stratified:")]
    stratified = stratified.drop_duplicates("run")
    stratified["run"] = stratified["run"].str.replace("stratified:", "")
    stratified = stratified.set_index("run")
    runs = [r for r in stratified.index if r in balanced.index
            and not r.startswith(("ablation", "baseline", "bucket"))]
    x = stratified.loc[runs, "pr_auc"]
    y = balanced.loc[runs, "pr_auc"]
    gained = y > x
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.plot([0.14, 0.33], [0.14, 0.33], color=GREY, lw=1.2, ls="--")
    ax.scatter(x[~gained], y[~gained], s=46, color=LIGHT, edgecolor=GREY, zorder=3, label="stratified better")
    ax.scatter(x[gained], y[gained], s=46, color=NAVY, zorder=4, label="balanced better")
    top = "neural_network/engine_plateau"
    ax.annotate("network, new search:\n+0.013", xy=(x[top], y[top]), xytext=(0.205, 0.30),
                fontsize=12, color=DARK, arrowprops=dict(arrowstyle="-", color=GREY))
    ax.set_xlim(0.14, 0.33)
    ax.set_ylim(0.14, 0.33)
    ax.set_xticks([0.15, 0.2, 0.25, 0.3])
    ax.set_yticks([0.15, 0.2, 0.25, 0.3])
    ax.set_xlabel("trained on stratified games", fontsize=13)
    ax.set_ylabel("trained on balanced games", fontsize=13)
    ax.legend(fontsize=12, frameon=False, loc="lower right")
    ax.set_title("test PR-AUC of all 32 models", fontsize=14, color=NAVY, fontweight="bold", loc="left")
    print("gained", int(gained.sum()), "of", len(runs))
    save(fig, "balanced_vs_stratified")


def stockfish():
    """Slide 7: illustration of a quiet position and a trap."""
    rng = np.random.default_rng(3)
    quiet = np.sort(np.clip(0.52 - np.abs(rng.normal(0, 0.05, 30)), 0, 1))[::-1]
    trap = np.sort(np.concatenate([[0.55], 0.55 - 0.2 - np.abs(rng.normal(0.15, 0.12, 29))]))[::-1]
    trap = np.clip(trap, 0.01, 1)
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.3), sharey=True)
    for ax, values, title in [(axes[0], quiet, "Quiet"), (axes[1], trap, "Trap")]:
        cut = values[0] - 0.15
        colors = [NAVY if v >= cut else RED for v in values]
        ax.bar(np.arange(1, 31), values, color=colors, width=0.8)
        ax.axhline(cut, color=DARK, ls="--", lw=1.2)
        bad = int((values < cut).sum())
        ax.set_title(f"{title}: {bad} of 30 lose", fontsize=16, color=NAVY, fontweight="bold")
        ax.set_xticks([1, 10, 20, 30])
        ax.set_xlabel("legal moves, best first", fontsize=13)
    axes[0].set_ylabel("win chance after the move", fontsize=13)
    axes[0].set_yticks([0, 0.25, 0.5], ["0 %", "25 %", "50 %"])
    axes[1].text(30.5, trap[0] - 0.13, "best − 15 points", fontsize=12, color=DARK, ha="right")
    fig.tight_layout(w_pad=1.0)
    save(fig, "stockfish")


# Back-rank example for the slide 'Would you play this move?'. White takes the free pawn on e5: with the bishop it is
# safe, with the rook Black mates in two (1...Rd1+ 2.Re1 Rxe1#). Checked below with python-chess.
EXAMPLE_FEN = "3r2k1/pb3ppp/1p6/4p3/5B2/1P6/P4PPP/4R1K1 w - - 0 25"


def board_png(board, name, lastmove=None, arrows=()):
    """Draw a board as python-chess draws it (the style of the boards on slide 2) and rasterise it."""
    import chess.svg
    svg = chess.svg.board(board, size=390, coordinates=True, lastmove=lastmove, arrows=list(arrows))
    page = pymupdf.open(stream=svg.encode(), filetype="svg")[0]
    page.get_pixmap(matrix=pymupdf.Matrix(2.6, 2.6)).save(OUT / f"{name}.png")
    print("wrote", name)


def stockfish_example():
    """The board before the move, after 1.Rxe5 and with Black's mating reply, as three pictures that fade in."""
    import chess
    import chess.svg
    board = chess.Board(EXAMPLE_FEN)
    rook = board.parse_san("Rxe5")
    line = board.copy()
    for san in ["Rxe5", "Rd1+", "Re1", "Rxe1#"]:
        line.push_san(san)
    assert line.is_checkmate(), "the example has to end in mate"
    board_png(board, "stockfish_move_before")
    after = board.copy()
    after.push(rook)
    board_png(after, "stockfish_move_after", lastmove=rook,
              arrows=[chess.svg.Arrow(chess.E1, chess.E5, color="#003056cc")])
    board_png(after, "stockfish_move_reply", lastmove=rook,
              arrows=[chess.svg.Arrow(chess.D8, chess.D1, color="#C0392Bdd")])


def stockfish_depth():
    """Slide 'Stockfish: why we used it': the two passes as blocks of half-moves, one column per move and one row per
    half-move ahead: the best 5 moves 10 half-moves deep, every legal move (about 30) 4 half-moves deep."""
    fig, ax = plt.subplots(figsize=(3.0, 1.25), facecolor=PANEL)
    ax.set_facecolor(PANEL)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    for x0, moves, depth in [(0, 5, 10), (11, 30, 4)]:
        for m in range(moves):
            for d in range(depth):
                ax.add_patch(plt.Rectangle((x0 + m, -d - 1), 0.78, 0.78, color=NAVY if d % 2 == 0 else BLUE, lw=0))
    ax.text(0, 0.5, "best 5\ndepth 10", ha="left", va="bottom", fontsize=11, color=DARK, fontweight="bold",
            linespacing=1.1)
    ax.text(11, 0.5, "every legal move\ndepth 4", ha="left", va="bottom", fontsize=11, color=DARK, fontweight="bold",
            linespacing=1.1)
    ax.annotate("", xy=(8.0, -10), xytext=(8.0, -0.2), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.2))
    ax.text(11, -6.5, "half-moves ahead", ha="left", va="center", fontsize=10, color=GREY)
    ax.set_xlim(-0.3, 41.2)
    ax.set_ylim(-10.4, 5.4)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(OUT / "stockfish_depth.png", transparent=False, facecolor=PANEL)
    plt.close(fig)
    print("wrote stockfish_depth")


def stockfish_panels():
    """Slide 'Stockfish: how hard is the choice?': the same quiet position and trap as stockfish(), one picture each,
    so that they can be revealed one by one. Fixed margins, so that the two pictures line up; the background is the
    panel's colour, so that each picture covers the question mark under it."""
    rng = np.random.default_rng(3)
    quiet = np.sort(np.clip(0.52 - np.abs(rng.normal(0, 0.05, 30)), 0, 1))[::-1]
    trap = np.sort(np.concatenate([[0.55], 0.55 - 0.2 - np.abs(rng.normal(0.15, 0.12, 29))]))[::-1]
    trap = np.clip(trap, 0.01, 1)
    for name, values in [("stockfish_quiet", quiet), ("stockfish_trap", trap)]:
        fig, ax = plt.subplots(figsize=(3.35, 2.75), facecolor=PANEL)
        ax.set_facecolor(PANEL)
        fig.subplots_adjust(left=0.22, right=0.97, bottom=0.2, top=0.95)
        cut = values[0] - 0.15
        ax.bar(np.arange(1, 31), values, color=[NAVY if v >= cut else RED for v in values], width=0.8)
        ax.axhline(cut, color=DARK, ls="--", lw=1.2)
        if name == "stockfish_trap":
            ax.text(30.5, cut + 0.025, "best − 15 points", fontsize=11, color=DARK, ha="right")
        ax.set_ylim(0, 0.6)
        ax.set_xticks([1, 10, 20, 30])
        ax.set_xlabel("legal moves, best first", fontsize=12)
        ax.set_yticks([0, 0.25, 0.5], ["0 %", "25 %", "50 %"], fontsize=12)
        ax.tick_params(axis="x", labelsize=12)
        ax.set_ylabel("win chance after the move", fontsize=12)
        fig.savefig(OUT / f"{name}.png", transparent=False, facecolor=PANEL)
        plt.close(fig)
        print("wrote", name)


def pca():
    """Slide 8: test PR-AUC with PCA against the kept features."""
    df = pd.read_csv(ROOT / "data" / "experiments" / "pca" / "results.csv")
    df = df[df["features"] == "engine"].set_index(["model", "pca"])["pr_auc_test"]
    sizes = ["5", "10", "20"]
    lr = [df["logistic_regression", k] for k in sizes] + [df["logistic_regression", "none"]]
    nb = [df["naive_bayes", k] for k in sizes] + [0.200]
    x = np.array([0, 1, 2, 3.4])
    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    ax.bar(x - 0.19, lr, width=0.36, color=NAVY, label="logistic regression")
    ax.bar(x + 0.19, nb, width=0.36, color=BLUE, label="naive Bayes")
    ax.hlines(lr[-1], -0.4, 3.6, color=NAVY, lw=1.2, ls="--")
    ax.hlines(nb[-1], -0.4, 3.6, color=BLUE, lw=1.2, ls="--")
    for xi, v in zip(x - 0.19, lr):
        ax.text(xi, v + 0.004, f"{v:.3f}", ha="center", fontsize=12, color=DARK)
    for xi, v in zip(x + 0.19, nb):
        ax.text(xi, v + 0.004, f"{v:.3f}", ha="center", fontsize=12, color=DARK)
    ax.axvline(2.7, color=GREY, lw=1, ls=":")
    ax.set_xticks(x, ["5 comp.", "10 comp.", "20 comp.", "no PCA"], fontsize=14)
    ax.set_xlim(-0.5, 3.75)
    ax.set_ylim(0.1, 0.25)
    ax.set_yticks([0.1, 0.15, 0.2, 0.25])
    ax.set_ylabel("test PR-AUC", fontsize=13)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.legend(loc="upper left", fontsize=12, frameon=False, ncol=2, bbox_to_anchor=(0, 1.18))
    save(fig, "pca")


LEARNERS = [
    ("Naive Bayes", 0.151, 0.200, 0.200),
    ("Logistic regression", 0.197, 0.235, 0.235),
    ("Linear SVM", 0.196, 0.232, 0.232),
    ("Decision tree", 0.238, 0.268, 0.268),
    ("Neural network", 0.240, 0.284, 0.279),
    ("Random forest", 0.252, 0.288, 0.288),
    ("Gradient boosting", 0.264, 0.307, 0.307),
    ("XGBoost", 0.267, 0.312, 0.312),
]


def learners():
    """Slide 10: test PR-AUC of every learner, with and without Stockfish."""
    rows = sorted(LEARNERS, key=lambda r: r[2])
    names = [r[0] for r in rows]
    context = [r[1] for r in rows]
    engine = [r[2] for r in rows]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.barh(y + 0.19, engine, height=0.38, color=NAVY, label="with Stockfish")
    ax.barh(y - 0.19, context, height=0.38, color=LIGHT, label="without")
    for yi, v in zip(y, engine):
        ax.text(v + 0.004, yi + 0.19, f"{v:.3f}", va="center", fontsize=14, color=DARK,
                fontweight="bold" if v == max(engine) else "normal")
    ax.axvline(0.083, color=RED, lw=2.2)
    ax.text(0.081, -0.85, "baseline 0.083", color=RED, fontsize=14, fontweight="bold", ha="right")
    ax.axvline(0.107, color=GREY, lw=1.5, ls="--")
    ax.text(0.110, -0.85, "best simple rule 0.107", color=GREY, fontsize=13)
    ax.set_yticks(y, names, fontsize=15)
    ax.set_xlim(0, 0.36)
    ax.set_ylim(-1.1, 8.1)
    ax.set_xlabel("PR-AUC on 70,000 test games (higher is better)", fontsize=14)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", fontsize=13, frameon=False, ncol=2, bbox_to_anchor=(0.0, 1.0))
    save(fig, "learners")


def ablation():
    """Slide 11: PR-AUC lost when a feature group is left out of XGBoost."""
    groups = [("Stockfish", 0.264), ("History", 0.271), ("Evaluation", 0.295),
              ("Board", 0.297), ("Rating", 0.302), ("Clock", 0.307), ("Game", 0.308)]
    names = [g[0] for g in groups][::-1]
    loss = [0.309 - g[1] for g in groups][::-1]
    fig, ax = plt.subplots(figsize=(4.9, 3.7))
    colors = [NAVY if v >= 0.03 else LIGHT for v in loss]
    ax.barh(names, loss, color=colors, height=0.62)
    for i, v in enumerate(loss):
        ax.text(v + 0.001, i, f"−{v:.3f}", va="center", fontsize=14, color=DARK)
    ax.set_xlim(0, 0.056)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=15)
    ax.set_title("PR-AUC lost without the group", fontsize=15, color=NAVY, fontweight="bold", loc="left")
    save(fig, "ablation")


def subgroups():
    """Slide 12: stack against baseline in all 26 subgroups."""
    df = pd.read_csv(EVAL / "by_subgroup.csv")
    df = df[df["run"].isin(["ensemble/stack", "bucket_rate/month"])]
    panels = [("speed", "Speed"), ("elo_band", "Rating"), ("phase", "Move number"),
              ("time_left", "Time left"), ("position", "Win chance")]
    sizes = [4, 7, 5, 5, 5]
    fig, axes = plt.subplots(1, 5, figsize=(10.2, 3.4), sharey=True,
                             gridspec_kw={"width_ratios": sizes})
    for ax, (dim, title) in zip(axes, panels):
        part = df[df["dimension"] == dim]
        stack = part[part["run"] == "ensemble/stack"].set_index("group")["pr_auc"]
        base = part[part["run"] == "bucket_rate/month"].set_index("group")["pr_auc"]
        x = np.arange(len(stack))
        ax.bar(x, stack.values, color=NAVY, width=0.7)
        ax.bar(x, base.loc[stack.index].values, color=RED, width=0.7)
        labels = [g.replace("-", "–") for g in stack.index]
        ax.set_xticks(x, labels, rotation=50, ha="right", fontsize=12)
        ax.set_title(title, fontsize=15, color=NAVY, fontweight="bold")
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("PR-AUC", fontsize=14)
    axes[0].set_yticks([0, 0.2, 0.4])
    axes[0].bar([0], [0], color=NAVY, label="our best model")
    axes[0].bar([0], [0], color=RED, label="baseline")
    fig.legend(loc="upper right", ncol=2, fontsize=13, frameon=False, bbox_to_anchor=(1.0, 1.1))
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.tight_layout(w_pad=0.4)
    save(fig, "subgroups")


def goal4():
    """Slide 12: balanced and stratified training games give the same scores."""
    names = [r[0] for r in LEARNERS]
    balanced = [r[2] for r in LEARNERS]
    stratified = [r[3] for r in LEARNERS]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.scatter(stratified, y, s=150, facecolor="white", edgecolor=GREY, lw=2.2, label="stratified", zorder=3)
    ax.scatter(balanced, y, s=55, color=NAVY, label="balanced", zorder=4)
    ax.set_yticks(y, names, fontsize=13)
    ax.set_xlim(0.18, 0.33)
    ax.set_xticks([0.2, 0.25, 0.3])
    ax.set_xlabel("PR-AUC", fontsize=13)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", color=LIGHT, lw=0.8)
    ax.legend(loc="lower right", fontsize=12, frameon=False)
    save(fig, "goal4")


def errors():
    """Backup: what caught and missed blunders look like."""
    cells = pd.read_csv(EVAL / "errors" / "cells.csv", index_col=0)
    rows = [("opp_last_loss", "Opponent's last loss\n(points)", 100),
            ("own_loss_recent", "Own recent loss\n(points)", 100),
            ("clock_rel", "Time left\n(% of clock)", 100),
            ("mover_elo", "Rating", 1)]
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.9))
    for ax, (col, title, scale) in zip(axes, rows):
        values = [cells.loc[col, c] * scale for c in ["caught", "missed", "quiet"]]
        ax.bar(["caught", "missed", "quiet"], values, color=[NAVY, RED, LIGHT], width=0.7)
        for i, v in enumerate(values):
            ax.text(i, v * 1.02, f"{v:,.0f}" if v > 100 else f"{v:.1f}", ha="center", fontsize=13, color=DARK)
        ax.set_title(title, fontsize=14, color=NAVY, fontweight="bold")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", length=0, labelsize=13)
        if col == "mover_elo":
            ax.set_ylim(1300, 1700)
    fig.tight_layout(w_pad=1.2)
    save(fig, "errors")


def calibration_crop():
    """Backup: left panel of the calibration figure, without its legend."""
    from PIL import Image

    image = Image.open(EVAL / "figures" / "calibration.png")
    width, height = image.size
    image.crop((0, int(height * 0.22), int(width * 0.48), height)).save(OUT / "calibration_left.png")
    print("wrote calibration_left")


def pdf_images():
    """Rasterise the board, the logo and the paper's diagrams."""
    sources = {
        "board": ROOT / "submission" / "proposal" / "blunder_example.pdf",
        "lichess": ROOT / "submission" / "proposal" / "lichess_logo.pdf",
        "selection": ROOT / "submission" / "final_paper" / "figures" / "selection.pdf",
    }
    for name, path in sources.items():
        page = pymupdf.open(path)[0]
        page.get_pixmap(dpi=300, alpha=True).save(OUT / f"{name}.png")
        print("wrote", name)


def main():
    OUT.mkdir(exist_ok=True)
    when_blunder()
    strata()
    learning_curves()
    variants()
    tuning()
    stack()
    balanced_vs_stratified()
    stockfish()
    stockfish_example()
    stockfish_panels()
    stockfish_depth()
    pca()
    learners()
    ablation()
    subgroups()
    goal4()
    errors()
    calibration_crop()
    pdf_images()


if __name__ == "__main__":
    main()
