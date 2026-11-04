import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier, kneighbors_graph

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


def geodesic_distances(X, k=3):
    E = cdist(X, X)
    A = kneighbors_graph(X, n_neighbors=k, mode="connectivity").toarray().astype(bool)
    A = A | A.T                                   # i~j if either is in the other's k-NN
    G = np.where(A, np.maximum(E, 1e-12), 0.0)    # 0 means "no edge"
    n_comp, labels = connected_components(csr_matrix(G), directed=False)
    bridges = []
    for a in range(n_comp):
        for b in range(a + 1, n_comp):
            ia, ib = np.flatnonzero(labels == a), np.flatnonzero(labels == b)
            sub = E[np.ix_(ia, ib)]
            r, c = np.unravel_index(np.argmin(sub), sub.shape)
            i, j = ia[r], ib[c]
            G[i, j] = G[j, i] = max(E[i, j], 1e-12)
            bridges.append((i, j, E[i, j]))
    # sparse on purpose: scipy's dense path would treat the 1e-12 duplicate edges as missing
    D = shortest_path(csr_matrix(G), method="D", directed=False)
    assert np.all(np.isfinite(D)), "graph is still disconnected"
    return D, n_comp, labels, bridges


def classical_mds(D, n_components=2):
    n = len(D)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    evals, evecs = np.linalg.eigh(B)
    idx = np.argsort(evals)[::-1][:n_components]
    return evecs[:, idx] * np.sqrt(np.maximum(evals[idx], 0))


def mds_gradient_descent(D, n_components=2, iters=500, n_init=4, seed=0, tol=1e-9):
    n = len(D)
    rng = np.random.RandomState(seed)
    best = (np.inf, None, None)
    for _ in range(n_init):
        Z = rng.randn(n, n_components) * D.std()
        history = []
        for _ in range(iters):
            Dz = squareform(pdist(Z))
            stress = np.sum(np.triu(Dz - D, 1) ** 2)
            history.append(stress)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(Dz > 0, (Dz - D) / Dz, 0.0)
            grad = 2 * (ratio.sum(axis=1)[:, None] * Z - ratio @ Z)
            Z = Z - grad / (2 * n)
            if len(history) > 1 and history[-2] - history[-1] < tol * history[-2]:
                break
        if history[-1] < best[0]:
            best = (history[-1], Z - Z.mean(axis=0), history)
    return best[1], best[0], best[2]


def residual_variance(D_target, Z):
    iu = np.triu_indices(len(Z), 1)
    r = np.corrcoef(D_target[iu], squareform(pdist(Z))[iu])[0, 1]
    return 1 - r ** 2


def align_to(Z, ref):
    Z = Z.copy()
    for a in range(Z.shape[1]):
        if np.dot(Z[:, a], ref[:, a]) < 0:
            Z[:, a] = -Z[:, a]
    return Z


def scatter(ax, Z, y, title, xlabel, ylabel):
    for c in range(3):
        ax.scatter(Z[y == c, 0], Z[y == c, 1], s=24, alpha=0.75, color=COLORS[c], marker=MARKERS[c], label=CLASSES[c])
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)


# part 5: non-linear components (ISOMAP)

def isomap_vs_pca(X, y, k=3):
    print(f"\n[Part 5] ISOMAP with {k}-nearest neighbours vs. PCA (2-D)")
    D_geo, n_comp, labels, bridges = geodesic_distances(X, k)
    print(f"  {k}-NN graph connected components: {n_comp}  (sizes {np.bincount(labels).tolist()})")
    for i, j, d in bridges:
        print(f"    bridged by edge {i} ({CLASSES[y[i]]}) <-> {j} ({CLASSES[y[j]]}), length {d:.4f} cm")
    print(f"  duplicate rows in the data: {len(X) - len(np.unique(X, axis=0))}")

    # 1) scikit-learn's Isomap (geodesics + classical MDS via kernel PCA)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # sklearn warns about the disconnected graph we just handled
        iso = Isomap(n_neighbors=k, n_components=2)
        Z_iso = iso.fit_transform(X)
    sk_D = getattr(iso, "dist_matrix_", None)
    if sk_D is not None and np.all(np.isfinite(sk_D)):
        print(f"  max |our geodesics - sklearn's| = {np.max(np.abs(sk_D - D_geo)):.2e}")
    else:
        print("  this sklearn version left infinite geodesics; using our bridged graph for sklearn-style embedding")
        Z_iso = classical_mds(D_geo)

    # 2) same geodesics, MDS fitted by gradient descent (the handout's description)
    Z_gd, stress, hist = mds_gradient_descent(D_geo)
    print(f"  gradient-descent MDS: {len(hist)} iterations, final raw stress {stress:.2f}, "
          f"normalized stress-1 {np.sqrt(stress / np.sum(np.triu(D_geo, 1) ** 2)):.4f}")

    # 3) PCA for comparison
    Z_pca = PCA(n_components=2).fit_transform(X)
    Z_iso = align_to(Z_iso, Z_pca)
    Z_gd = align_to(Z_gd, Z_pca)
    D_euc = squareform(pdist(X))

    rows = [
        ("PCA (2 PCs)", Z_pca, D_euc),
        ("ISOMAP, sklearn (classical MDS)", Z_iso, D_geo),
        ("ISOMAP, gradient-descent MDS", Z_gd, D_geo),
    ]
    print(f"\n  {'Method':<34} | {'resid. var.':<11} | {'5-NN CV acc':<11} | {'1-NN CV acc':<11}")
    print("  " + "-" * 76)
    metrics = {}
    for name, Z, Dt in rows:
        rv = residual_variance(Dt, Z)
        a5, a1 = knn_cv_accuracy(Z, y, 5), knn_cv_accuracy(Z, y, 1)
        metrics[name] = (rv, a5, a1)
        print(f"  {name:<34} | {rv:<11.4f} | {a5:<11.3f} | {a1:<11.3f}")
    print(f"  {'(all 4 original features)':<34} | {'-':<11} | {knn_cv_accuracy(X, y, 5):<11.3f} | {knn_cv_accuracy(X, y, 1):<11.3f}")

    # how much PCA-2D vs ISOMAP preserves *Euclidean* structure (compression view)
    rv_iso_euc = residual_variance(D_euc, Z_iso)
    print(f"\n  residual variance vs Euclidean distances: PCA {metrics['PCA (2 PCs)'][0]:.4f}, ISOMAP {rv_iso_euc:.4f}")

    # sensitivity to k
    print(f"\n  {'k':<3} | {'components':<10} | {'ISOMAP resid. var.':<18} | {'5-NN CV acc':<11}")
    print("  " + "-" * 52)
    sens = []
    for kk in (3, 5, 8, 12, 20):
        Dk, nc, _, _ = geodesic_distances(X, kk)
        Zk = classical_mds(Dk)
        sens.append((kk, nc, residual_variance(Dk, Zk), knn_cv_accuracy(Zk, y)))
        print(f"  {kk:<3} | {nc:<10} | {sens[-1][2]:<18.4f} | {sens[-1][3]:.3f}")

    # figures
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    scatter(axes[0], Z_iso, y, f"ISOMAP (sklearn, k={k}): 5-NN CV acc = {metrics[rows[1][0]][1]:.3f}",
            "ISOMAP component 1", "ISOMAP component 2")
    scatter(axes[1], Z_gd, y, f"ISOMAP geodesics + gradient-descent MDS: 5-NN CV acc = {metrics[rows[2][0]][1]:.3f}",
            "MDS component 1", "MDS component 2")
    for i, j, _ in bridges:
        axes[0].plot(*Z_iso[[i, j]].T, "k--", linewidth=1, alpha=0.6)
        axes[1].plot(*Z_gd[[i, j]].T, "k--", linewidth=1, alpha=0.6, label="Bridging edge")
    axes[1].legend(fontsize=9)
    fig.suptitle(f"Part 5: ISOMAP embedding of Iris, {k}-nearest neighbours")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a3_part5_isomap.png"), dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    scatter(axes[0], Z_pca, y, f"PCA: 5-NN CV acc = {metrics[rows[0][0]][1]:.3f}, "
            f"resid. var. = {metrics[rows[0][0]][0]:.3f}", "PC1", "PC2")
    scatter(axes[1], Z_iso, y, f"ISOMAP (k={k}): 5-NN CV acc = {metrics[rows[1][0]][1]:.3f}, "
            f"resid. var. = {metrics[rows[1][0]][0]:.3f}", "ISOMAP component 1", "ISOMAP component 2")
    axes[0].legend(fontsize=9)
    fig.suptitle("Part 5: PCA vs. ISOMAP, 2-D")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a3_part5_pca_vs_isomap.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(np.arange(1, len(hist) + 1), hist, color="purple", linewidth=2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Raw stress (log scale)")
    ax.set_title("Part 5: Gradient-descent MDS convergence (best of 4 random starts)")
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a3_part5_mds_convergence.png"), dpi=120)
    plt.close(fig)
    return metrics, sens


if __name__ == "__main__":
    print("=" * 70)
    print("SYDE 572 - Assignment 3, Part 5: Non-linear Components (ISOMAP)")
    print("=" * 70)
    X, y = load_iris_data()
    isomap_vs_pca(X, y, k=3)
    print("\nPart 5 complete.")
