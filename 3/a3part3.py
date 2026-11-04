import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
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


def fix_signs(components):
    comps = components.copy()
    for i in range(len(comps)):
        if comps[i, np.argmax(np.abs(comps[i]))] < 0:
            comps[i] = -comps[i]
    return comps


def knn_cv_accuracy(Z, y, k=5, folds=10, seed=0):
    Z = np.asarray(Z).reshape(len(y), -1)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    return cross_val_score(KNeighborsClassifier(n_neighbors=k), Z, y, cv=cv).mean()


# part 3: pca

def pca_iris(X, y):
    print("\n[Part 3] PCA on Iris (centred, unscaled; sklearn.decomposition.PCA)")
    pca = PCA(n_components=4).fit(X)
    W = fix_signs(pca.components_)          # rows are the unit PC vectors w_1..w_4
    mu = pca.mean_
    Z = (X - mu) @ W.T                      # scores, consistent with the sign-fixed W

    # sanity checks: orthonormal axes, and they match the covariance eigenvectors
    assert np.allclose(W @ W.T, np.eye(4), atol=1e-10)
    evals, evecs = np.linalg.eigh(np.cov(X, rowvar=False))
    assert np.allclose(np.sort(evals)[::-1], pca.explained_variance_)
    assert np.allclose(np.abs(fix_signs(evecs[:, ::-1].T)), np.abs(W), atol=1e-8)

    print(f"  mean = {np.round(mu, 4)}")
    print(f"\n  {'PC':<4} | " + " | ".join(f"{f:<12}" for f in FEATURES) + " | eigenvalue")
    print("  " + "-" * 76)
    for i in range(4):
        print(f"  {'PC' + str(i + 1):<4} | " + " | ".join(f"{v:<+12.4f}" for v in W[i])
              + f" | {pca.explained_variance_[i]:.4f}")

    print("\n  5-NN CV accuracy on PCA scores:")
    for k in (1, 2, 3, 4):
        print(f"    top {k}: {knn_cv_accuracy(Z[:, :k], y):.3f}")

    # 1-D: PC1 only
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    bins = np.linspace(Z[:, 0].min(), Z[:, 0].max(), 30)
    jitter = np.random.RandomState(0).uniform(-0.3, 0.3, len(y))
    for c in range(3):
        axes[0].hist(Z[y == c, 0], bins=bins, alpha=0.55, color=COLORS[c], label=CLASSES[c])
        axes[1].scatter(Z[y == c, 0], c + jitter[y == c], s=14, alpha=0.7, color=COLORS[c], marker=MARKERS[c])
    axes[0].set_ylabel("Count")
    axes[0].legend(fontsize=9)
    axes[0].set_title(f"Part 3: Projection onto PC1 only ({pca.explained_variance_ratio_[0]*100:.2f}% of variance)")
    axes[1].set_yticks([0, 1, 2])
    axes[1].set_yticklabels(["setosa", "versicolor", "virginica"])
    axes[1].set_xlabel("PC1 score $z_1$")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a3_part3_pca_1d.png"), dpi=120)
    plt.close(fig)

    # 2-D: PC1 vs PC2, with the original feature axes drawn as loadings
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for c in range(3):
        ax.scatter(Z[y == c, 0], Z[y == c, 1], s=26, alpha=0.75, color=COLORS[c], marker=MARKERS[c], label=CLASSES[c])
    scale = 2.5
    for j, f in enumerate(FEATURES):
        ax.arrow(0, 0, scale * W[0, j], scale * W[1, j], color="black", width=0.01, head_width=0.08, alpha=0.7)
        dy = {"Petal width": -0.22, "Petal length": -0.12}.get(f, 0.05)   # keep labels off each other
        ax.text(scale * W[0, j] * 1.08, scale * W[1, j] * 1.08 + dy, f, fontsize=9,
                bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1))
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.2f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.2f}%)")
    ax.set_title("Part 3: Projection onto the top 2 PCs (arrows = original features, x2.5)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a3_part3_pca_2d.png"), dpi=120)
    plt.close(fig)

    # 3-D: PC1, PC2, PC3
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    for c in range(3):
        ax.scatter(Z[y == c, 0], Z[y == c, 1], Z[y == c, 2], s=20, alpha=0.8, color=COLORS[c],
                   marker=MARKERS[c], label=CLASSES[c])
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title("Part 3: Projection onto the top 3 PCs")
    ax.view_init(elev=20, azim=-60)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a3_part3_pca_3d.png"), dpi=120)
    plt.close(fig)
    return pca, W, Z


# part 4: data compression

def data_compression(X, W):
    print("\n[Part 4] Variance explained, via Frobenius norms of the centred data")
    Xc = X - X.mean(axis=0)
    total = np.linalg.norm(Xc, "fro") ** 2
    evals = np.linalg.svd(Xc, compute_uv=False) ** 2      # squared singular values
    print(f"  ||Xc||_F^2 = {total:.4f}  (= sum of squared singular values {evals.sum():.4f})")
    print(f"\n  {'k':<3} | {'||Xc - Xhat_k||_F^2':<20} | {'explained (Frobenius)':<22} | {'explained (eigenvalues)':<22}")
    print("  " + "-" * 78)
    out = []
    for k in range(5):
        Wk = W[:k]
        Xhat = (Xc @ Wk.T) @ Wk if k else np.zeros_like(Xc)
        resid = np.linalg.norm(Xc - Xhat, "fro") ** 2
        frob = 1 - resid / total
        eig = evals[:k].sum() / evals.sum()
        assert np.isclose(frob, eig)
        out.append((k, resid, frob))
        print(f"  {k:<3} | {resid:<20.4f} | {frob*100:>21.2f}% | {eig*100:>21.2f}%")
    k50 = next(k for k, _, f in out if f >= 0.5)
    print(f"\n  2-D representation explains {out[2][2]*100:.2f}% of the variance")
    print(f"  PCs needed for >= 50%: {k50}")

    # same question on standardized data, as a robustness check
    Xs = Xc / X.std(axis=0)
    r = PCA().fit(Xs).explained_variance_ratio_
    print(f"  (standardized data instead: PC ratios {np.round(r*100, 2)}, 2-D = {r[:2].sum()*100:.2f}%, "
          f"PCs for 50% = {int(np.argmax(np.cumsum(r) >= 0.5)) + 1})")

    fig, ax = plt.subplots(figsize=(8, 5))
    ks = np.arange(1, 5)
    ratios = evals / evals.sum()
    ax.bar(ks, ratios * 100, color="steelblue", alpha=0.8, label="Individual PC")
    ax.plot(ks, np.cumsum(ratios) * 100, "o-", color="red", linewidth=2, label="Cumulative")
    ax.axhline(50, color="black", linestyle="--", linewidth=1, label="50% threshold")
    for k, v in zip(ks, np.cumsum(ratios) * 100):
        ax.annotate(f"{v:.2f}%", (k, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_xticks(ks)
    ax.set_xlabel("Number of principal components $k$")
    ax.set_ylabel("Variance explained (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Part 4: Variance explained, $1 - \\|X_c - \\hat{X}_k\\|_F^2 / \\|X_c\\|_F^2$")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a3_part4_variance.png"), dpi=120)
    plt.close(fig)
    return out, k50


if __name__ == "__main__":
    print("=" * 70)
    print("SYDE 572 - Assignment 3, Parts 3 & 4: PCA and Data Compression")
    print("=" * 70)
    X, y = load_iris_data()
    pca, W, Z = pca_iris(X, y)
    data_compression(X, W)
    print("\nParts 3 & 4 complete.")
