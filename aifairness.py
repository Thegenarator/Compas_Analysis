# Install AIF360 if not installed
# !pip install aif360 pandas matplotlib sklearn

import pandas as pd
import matplotlib.pyplot as plt
from aif360.datasets import CompasDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------
# 1. Load COMPAS Dataset
# ---------------------------
data = CompasDataset()

# Protected attribute: race
privileged_groups = [{'race': 1}]     # Caucasian
unprivileged_groups = [{'race': 0}]   # African-American

# ---------------------------
# 2. Bias Metrics Before Correction
# ---------------------------
metric = BinaryLabelDatasetMetric(
    data,
    privileged_groups=privileged_groups,
    unprivileged_groups=unprivileged_groups
)

print("Mean difference:", metric.mean_difference())
print("Disparate impact:", metric.disparate_impact())

# ---------------------------
# 3. Train a baseline model
# ---------------------------
X = data.features
y = data.labels.ravel()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)
preds = model.predict(X_test)

# Convert predictions back to AIF360 dataset format
data_test = data.copy(deepcopy=True)
data_test.features = X_test
data_test.labels = preds.reshape(-1, 1)

cm = ClassificationMetric(
    data,
    data_test,
    privileged_groups=privileged_groups,
    unprivileged_groups=unprivileged_groups
)

# False positive rate disparity
fpr_priv = cm.false_positive_rate(privileged=True)
fpr_unpriv = cm.false_positive_rate(privileged=False)

print("FPR Privileged:", fpr_priv)
print("FPR Unprivileged:", fpr_unpriv)

# ---------------------------
# 4. Visualization
# ---------------------------
plt.bar(["Privileged (White)", "Unprivileged (Black)"],
        [fpr_priv, fpr_unpriv],
        color=["green", "red"])

plt.title("False Positive Rate by Race (Baseline Model)")
plt.ylabel("FPR")
plt.show()

# ---------------------------
# 5. Bias Mitigation Using Reweighing
# ---------------------------
rw = Reweighing(privileged_groups, unprivileged_groups)
data_transformed = rw.fit_transform(data)

metric_after = BinaryLabelDatasetMetric(
    data_transformed,
    privileged_groups=privileged_groups,
    unprivileged_groups=unprivileged_groups
)

print("Mean difference after reweighing:", metric_after.mean_difference())
print("Disparate impact after reweighing:", metric_after.disparate_impact())
