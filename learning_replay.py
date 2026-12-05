"""Task #4 extension: replay the 301 saved linear-classifier states.

The saved states take standardized petal measurements in the order
[petal length, petal width]; the scaler is fitted on the same training
split as main.py (test_size=0.3, stratify=y, random_state=42).

Outputs
-------
outputs/learning_replay.png : six snapshots + training/validation curves
outputs/learning_replay.gif : frame-by-frame replay over all 301 epochs
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame, PROBE_XLIM, PROBE_YLIM

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
SNAPSHOTS = [0, 5, 20, 60, 150, 300]


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=.3,
                                  stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])
    states = np.load(ROOT / "data" / "learning_states.npz")
    weights, biases = states["weights"], states["biases"]
    hist = np.genfromtxt(ROOT / "data" / "learning_history.csv",
                         delimiter=",", names=True)
    epochs = hist["epoch"].astype(int)
    train_acc, val_acc = hist["train_accuracy"], hist["val_accuracy"]

    xx, yy = np.meshgrid(np.linspace(*PROBE_XLIM, 160),
                         np.linspace(*PROBE_YLIM, 120))
    std = scaler.transform(np.c_[xx.ravel(), yy.ravel()])
    z_train, z_val = scaler.transform(X[train]), scaler.transform(X[val])

    def acc(e, z, labels):
        return float(((z @ weights[e] + biases[e]).argmax(axis=1) == labels).mean())

    print("state  history(train, val)  recomputed(train, val)")
    for e in (0, 15, 300):
        print(f"{e:5d}  ({train_acc[e]:.4f}, {val_acc[e]:.4f})  "
              f"({acc(e, z_train, y[train]):.4f}, {acc(e, z_val, y[val]):.4f})")

    # ---- contact sheet: six snapshots + accuracy curves -------------------
    plt.rcParams.update({"font.size": 10})
    fig = plt.figure(figsize=(10, 4.4), layout="constrained")
    gs = fig.add_gridspec(2, 4)
    cells = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)]
    for e, (r, c) in zip(SNAPSHOTS, cells):
        ax = fig.add_subplot(gs[r, c])
        draw_frame(ax, (weights[e], biases[e]), std, xx.shape, X, y)
        ax.set_title(f"epoch {e} · val {val_acc[e]:.1%}", fontsize=10)
    ax = fig.add_subplot(gs[1, 2:4])
    ax.plot(epochs, train_acc, label="train", lw=1.5)
    ax.plot(epochs, val_acc, label="validation", lw=1.5)
    ax.scatter(SNAPSHOTS, val_acc[SNAPSHOTS], c="k", s=18, zorder=3)
    for e in SNAPSHOTS:
        ax.annotate(str(e), (e, val_acc[e]), fontsize=7,
                    xytext=(3, -9), textcoords="offset points")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0.2, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    ax.set_title("accuracy history (301 saved epochs)", fontsize=10)
    fig.suptitle("Task #4 extension: replaying the saved classifier states",
                 fontsize=12)
    fig.savefig(OUT / "learning_replay.png", dpi=200)
    plt.close(fig)
    print("SAVED learning_replay (contact sheet)")

    # ---- gif: every saved epoch -----------------------------------------
    fig, (ax_map, ax_acc) = plt.subplots(
        1, 2, figsize=(9, 4.2), layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.1]})

    def frame(e):
        ax_map.clear()
        ax_acc.clear()
        draw_frame(ax_map, (weights[e], biases[e]), std, xx.shape, X, y)
        ax_map.set_title(f"epoch {e} · val {val_acc[e]:.1%}", fontsize=10)
        ax_acc.plot(epochs, train_acc, lw=1.2, label="train")
        ax_acc.plot(epochs, val_acc, lw=1.2, label="validation")
        ax_acc.axvline(e, color="k", lw=1)
        ax_acc.set_xlim(0, epochs[-1])
        ax_acc.set_ylim(0.2, 1.02)
        ax_acc.set_xlabel("epoch")
        ax_acc.set_ylabel("accuracy")
        ax_acc.grid(alpha=0.3)
        ax_acc.legend(loc="lower right", fontsize=8)

    anim = FuncAnimation(fig, frame, frames=len(epochs), interval=50)
    anim.save(OUT / "learning_replay.gif", writer=PillowWriter(fps=15), dpi=90)
    plt.close(fig)
    print("SAVED learning_replay (gif)")


if __name__ == "__main__":
    main()
