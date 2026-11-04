import os
import numpy as np
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, "media")
os.makedirs(MEDIA, exist_ok=True)

# part 1 dataset: 5 examples, 2 features
X = np.array([[-2, -1],
              [-1,  0],
              [ 0,  1],
              [ 1,  2],
              [ 2,  3]], dtype=float)


# helper functions

def first_principal_component(X):
    mu = X.mean(axis=0)
    Xc = X - mu
    C = Xc.T @ Xc / len(X)                      # 1/n covariance (scale doesn't change the eigenvectors)
    evals, evecs = np.linalg.eigh(C)            # eigh: C is symmetric, returns ascending eigenvalues
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    w1 = evecs[:, 0]
    if w1[np.flatnonzero(np.abs(w1) > 1e-12)[0]] < 0:
        w1 = -w1
    return mu, w1, evals, evecs


def reconstruction_error(x, mu, w):
    z = w @ (x - mu)
    x_hat = mu + z * w
    return z, x_hat, np.linalg.norm(x - x_hat)


# part 1: pca_by_hand

def pca_by_hand(X, test_points=((3, 3), (3, 4))):
    print("\n[Part 1] PCA by hand - numerical check")
    mu, w1, evals, evecs = first_principal_component(X)
    print(f"  mean            = {mu}")
    print(f"  centred data    =\n{X - mu}")
    print(f"  covariance (1/n)=\n{(X - mu).T @ (X - mu) / len(X)}")
    print(f"  eigenvalues     = {evals}")
    print(f"  PC1 w1          = {w1}  (1/sqrt(2) = {1/np.sqrt(2):.6f})")
    assert np.isclose(np.linalg.norm(w1), 1.0)

    # cross-check with SVD of the centred data
    _, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    assert np.allclose(np.abs(Vt[0]), np.abs(w1)), "SVD and eigendecomposition disagree"
    print(f"  singular values = {S}  (S^2/n = {S**2 / len(X)})")

    results = []
    print(f"\n  {'Point':<10} | {'z':<10} | {'x_hat':<18} | {'L2 error':<10} | {'error if NOT centred':<10}")
    print("  " + "-" * 72)
    for p in test_points:
        p = np.array(p, dtype=float)
        z, x_hat, err = reconstruction_error(p, mu, w1)
        _, _, err_nc = reconstruction_error(p, np.zeros(2), w1)   # common mistake, for comparison
        results.append((p, z, x_hat, err))
        label = f"({p[0]:g}, {p[1]:g})"
        print(f"  {label:<10} | {z:<10.4f} | {str(np.round(x_hat, 4)):<18} | {err:<10.4f} | {err_nc:<10.4f}")

    # figure: data, mean, PC1 line, and the two reconstructions
    fig, ax = plt.subplots(figsize=(7, 6))
    t = np.linspace(-4.5, 4.5, 2)
    line = mu[None, :] + t[:, None] * w1[None, :]
    ax.plot(line[:, 0], line[:, 1], "-", color="gray", linewidth=1.5,
            label=r"PC1 line: $\mu + z\,w_1$")
    ax.scatter(X[:, 0], X[:, 1], s=60, color="blue", zorder=3, label="Training data")
    ax.scatter(*mu, s=110, marker="X", color="black", zorder=4, label=r"Mean $\mu = (0, 1)$")
    colors = ["red", "darkgreen"]
    for (p, z, x_hat, err), c in zip(results, colors):
        ax.scatter(*p, s=80, marker="s", color=c, zorder=4,
                   label=f"Test point ({p[0]:g}, {p[1]:g}): error = {err:.4f}")
        ax.scatter(*x_hat, s=80, marker="o", facecolors="none", edgecolors=c, linewidths=2, zorder=4)
        if err > 1e-9:
            ax.plot([p[0], x_hat[0]], [p[1], x_hat[1]], "--", color=c, linewidth=2)
    ax.set_aspect("equal")
    ax.set_xlim(-3, 4.5)
    ax.set_ylim(-2, 5)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title("Part 1: First PC and reconstructions (hollow = $\\hat{x}$)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(MEDIA, "plot_a3_part1_pca_by_hand.png"), dpi=120)
    plt.close(fig)
    return mu, w1, results


if __name__ == "__main__":
    print("=" * 70)
    print("SYDE 572 - Assignment 3, Part 1: PCA by Hand")
    print("=" * 70)
    pca_by_hand(X)
    print("\nPart 1 complete.")
