import numpy as np
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt

#gen norm 2d set
X, _ = make_blobs(n_samples=500, n_features=2, centers=None,
                  cluster_std=1.0, center_box=(-1, 1), random_state=0)

#5 random projection vectors
proj_vectors = np.random.multivariate_normal(mean=[0, 0], cov=np.eye(2), size=5)
proj_vectors /= np.linalg.norm(proj_vectors, axis=1, keepdims=True)

#comp anomaly score

def compute_scores(X_test, bins=20):
    scores = np.zeros(X_test.shape[0])

    for v in proj_vectors:
        proj = X @ v
        proj_test = X_test @ v

        #histogram
        hist, edges = np.histogram(proj, bins=bins, range=(-6, 6), density=True)

        #prob for each test point
        inds = np.searchsorted(edges, proj_test, side="right") - 1
        inds = np.clip(inds, 0, bins - 1)
        probs = hist[inds]

        scores += probs

    return scores / len(proj_vectors)

#test dataset uniform
X_test = np.random.uniform(-3, 3, size=(500, 2))
scores = compute_scores(X_test, bins=20)

plt.scatter(X_test[:, 0], X_test[:, 1], c=scores, cmap="viridis")
plt.colorbar(label="Anomaly Score")
plt.title("LODA-like scoring (20 bins)")
plt.show()
