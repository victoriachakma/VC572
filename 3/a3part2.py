import os
from itertools import combinations
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, "media")
os.makedirs(MEDIA, exist_ok=True)

FEATURES = ["Sepal length", "Sepal width", "Petal length", "Petal width"]
CLASSES = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
COLORS = ["tab:blue", "tab:orange", "tab:green"]
MARKERS = ["o", "s", "^"]


# helper functions

def load_iris_data():
    local = os.path.join(HERE, "iris.data")
    if os.path.exists(local):
        rows = [ln.strip().split(",") for ln in open(local) if ln.strip()]
        X = np.array([[float(v) for v in r[:4]] for r in rows])
        y = np.array([CLASSES.index(r[4]) for r in rows])
    else:
        from sklearn.datasets import load_iris
        d = load_iris()
        X, y = d.data.astype(float), d.target.astype(int)
    assert X.shape == (150, 4) and np.bincount(y).tolist() == [50, 50, 50], "unexpected Iris shape"
    return X, y


def knn_cv_accuracy(Z, y, k=5, folds=10, seed=0):
    Z = np.asarray(Z).reshape(len(y), -1)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return cross_val_score(KNeighborsClassifier(n_neighbors=k), Z, y, cv=cv).mean()


def class_overlap_1d(x, y):
    rng = {c: (x[y == c].min(), x[y == c].max()) for c in range(3)}
    setosa_disjoint = rng[0][1] < min(rng[1][0], rng[2][0]) or rng[0][0] > max(rng[1][1], rng[2][1])
    lo, hi = max(rng[1][0], rng[2][0]), min(rng[1][1], rng[2][1])
    n_overlap = int(np.sum((x >= lo) & (x <= hi) & (y > 0))) if lo <= hi else 0
    return setosa_disjoint, n_overlap


# part 2: data_visualization

def plot_1d_marginals(X, y):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for j, ax in enumerate(axes.ravel()):
        bins = np.linspace(X[:, j].min(), X[:, j].max(), 25)
        for c in range(3):
            ax.hist(X[y == c, j], bins=bins, alpha=0.55, color=COLORS[c], label=CLASSES[c])
        ax.set_xlabel(f"{FEATURES[j]} (cm)")
        ax.set_ylabel("Count")
        ax.set_title(f"{FEATURES[j]}: 5-NN CV acc = {knn_cv_accuracy(X[:, j], y):.3f}")
        ax.grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("Part 2: 1-D marginals (one feature at a time)")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a3_part2_1d.png"), dpi=120)
    plt.close(fig)


def plot_2d_marginals(X, y):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    for ax, (i, j) in zip(axes.ravel(), combinations(range(4), 2)):
        for c in range(3):
            ax.scatter(X[y == c, i], X[y == c, j], s=22, alpha=0.75, color=COLORS[c],
                       marker=MARKERS[c], label=CLASSES[c])
        ax.set_xlabel(f"{FEATURES[i]} (cm)")
        ax.set_ylabel(f"{FEATURES[j]} (cm)")
        ax.set_title(f"5-NN CV acc = {knn_cv_accuracy(X[:, [i, j]], y):.3f}", fontsize=11)
        ax.grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Part 2: 2-D marginals (all 6 feature pairs)")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a3_part2_2d.png"), dpi=120)
    plt.close(fig)


def plot_3d_marginals(X, y):
    fig = plt.figure(figsize=(14, 10))
    for n, idx in enumerate(combinations(range(4), 3)):
        ax = fig.add_subplot(2, 2, n + 1, projection="3d")
        for c in range(3):
            ax.scatter(*(X[y == c][:, k] for k in idx), s=18, alpha=0.8, color=COLORS[c],
                       marker=MARKERS[c], label=CLASSES[c])
        ax.set_xlabel(FEATURES[idx[0]], fontsize=9)
        ax.set_ylabel(FEATURES[idx[1]], fontsize=9)
        ax.set_zlabel(FEATURES[idx[2]], fontsize=9)
        ax.set_title(f"5-NN CV acc = {knn_cv_accuracy(X[:, list(idx)], y):.3f}", fontsize=11)
        ax.view_init(elev=20, azim=-60)
    fig.axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Part 2: 3-D marginals (all 4 feature triples)")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a3_part2_3d.png"), dpi=120)
    plt.close(fig)


def data_visualization(X, y):
    print("\n[Part 2] Marginal views of Iris and how well each separates the classes")
    print("  (score = mean 10-fold stratified CV accuracy of 5-NN using only those features)")
    print(f"\n  {'Features':<56} | {'5-NN CV acc':<11}")
    print("  " + "-" * 70)
    scores = {}
    for r in (1, 2, 3, 4):
        for idx in combinations(range(4), r):
            name = " + ".join(FEATURES[k] for k in idx)
            scores[idx] = knn_cv_accuracy(X[:, list(idx)], y)
            print(f"  {name:<56} | {scores[idx]:.3f}")

    print(f"\n  {'Feature':<14} | {'setosa disjoint?':<16} | {'# vers/virg pts in overlap':<26}")
    print("  " + "-" * 62)
    for j in range(4):
        dis, n = class_overlap_1d(X[:, j], y)
        print(f"  {FEATURES[j]:<14} | {str(dis):<16} | {n}")
    gap = X[y > 0, 2].min() - X[y == 0, 2].max()
    print(f"\n  Petal length: setosa max = {X[y == 0, 2].max()}, others min = {X[y > 0, 2].min()} (gap {gap:.1f} cm)")

    plot_1d_marginals(X, y)
    plot_2d_marginals(X, y)
    plot_3d_marginals(X, y)
    return scores


if __name__ == "__main__":
    print("=" * 70)
    print("SYDE 572 - Assignment 3, Part 2: Data Visualization")
    print("=" * 70)
    X, y = load_iris_data()
    data_visualization(X, y)
    print("\nPart 2 complete.")
