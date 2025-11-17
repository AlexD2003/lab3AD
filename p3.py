import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from pyod.models.iforest import IForest
from pyod.models.loda import LODA
from pyod.models.dif import DIF
from pyod.utils.utility import standardizer


#dataloader
data = loadmat("shuttle.mat")


X = data["X"]
y = data["y"].ravel()


#results storage
ba_if, ba_loda, ba_dif = [], [], []
auc_if, auc_loda, auc_dif = [], [], []


#run 10 times
for run in range(10):
    print(f"Run {run+1}/10")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.4, stratify=y
    )

    #Normalize data
    X_train_s, X_test_s = standardizer(X_train, X_test)

    #IForest
    m_if = IForest(contamination=0.02)
    m_if.fit(X_train_s)

    s_if = m_if.decision_function(X_test_s)
    pred_if = m_if.predict(X_test_s)

    ba_if.append(balanced_accuracy_score(y_test, pred_if))
    auc_if.append(roc_auc_score(y_test, s_if))

    #LODA
    m_loda = LODA(n_bins=20, contamination=0.02)
    m_loda.fit(X_train_s)

    s_loda = m_loda.decision_function(X_test_s)
    pred_loda = m_loda.predict(X_test_s)

    ba_loda.append(balanced_accuracy_score(y_test, pred_loda))
    auc_loda.append(roc_auc_score(y_test, s_loda))

    #DIF
    try:
        m_dif = DIF(
            hidden_neurons=[8],
            epochs=1,
            batch_size=128,
            contamination=0.02
        )
        m_dif.fit(X_train_s)

        s_dif = m_dif.decision_function(X_test_s)
        pred_dif = m_dif.predict(X_test_s)

        ba_dif.append(balanced_accuracy_score(y_test, pred_dif))
        auc_dif.append(roc_auc_score(y_test, s_dif))

    except Exception as e:
        print("DIF failed or too slow, skipping it.")
        ba_dif.append(np.nan)
        auc_dif.append(np.nan)

#results
print("\nMean Balanced Accuracy:")
print("IForest:", np.mean(ba_if))
print("LODA:", np.mean(ba_loda))
print("DIF:", np.nanmean(ba_dif))

print("\nMean ROC AUC:")
print("IForest:", np.mean(auc_if))
print("LODA:", np.mean(auc_loda))
print("DIF:", np.nanmean(auc_dif))
