import numpy as np
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
from pyod.models.iforest import IForest
from pyod.models.dif import DIF
from pyod.models.loda import LODA

#gen 2 clusters
X, _ = make_blobs(n_samples=1000, centers=[(10,0), (0,10)], cluster_std=1.0, random_state=0)

#test data uniform
X_test = np.random.uniform(-10, 20, size=(1000, 2))

#fit iforest
model_if = IForest(contamination=0.02, random_state=0)
model_if.fit(X)
s_if = model_if.decision_function(X_test)

#DIF
model_dif = DIF(hidden_neurons=[32, 16], contamination=0.02, random_state=0)
model_dif.fit(X)
s_dif = model_dif.decision_function(X_test)

#LODA
model_loda = LODA(n_bins=20, contamination=0.02)
model_loda.fit(X)
s_loda = model_loda.decision_function(X_test)

#plot
fig, axs = plt.subplots(1, 3, figsize=(15, 4))

axs[0].scatter(X_test[:, 0], X_test[:, 1], c=s_if, cmap='viridis')
axs[0].set_title('IForest Scores')

axs[1].scatter(X_test[:, 0], X_test[:, 1], c=s_dif, cmap='viridis')
axs[1].set_title('Deep Isolation Forest')

axs[2].scatter(X_test[:, 0], X_test[:, 1], c=s_loda, cmap='viridis')
axs[2].set_title('LODA Scores')

plt.tight_layout()
plt.show()

