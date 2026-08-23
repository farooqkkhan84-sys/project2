import pandas as pd 
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import(
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

import matplotlib.pyplot as plt
import seaborn as sns

print("Loading Dataset...")

df = pd.read_csv("Creditcard.csv")

print("\n Dataset Loaded Successfully!")
print("Shape:", df.shape)

print("\n First 5 Rows:")
print(df.head())


print("\n Dataset Information:")
print(df.info())

print("\n Missing Values:")
print(df.isnull().sum())


print("\n Fraud Percentage:")

print(df["Class"].value_counts(normalize=True) * 100)


x= df.drop("Class", axis=1)
y= df["Class"]


print("\n Features Shape:", x.shape)
print("Target Shape:", y.shape)


x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n Training Data:", x_train.shape)
print("Testing Data:", x_test.shape)


print("\n=========================")
print("LOGISTIC REGRESSION")
print("===========================")

logistic_pipeline = Pipeline ([

("scaler", StandardScaler()),

("smote", SMOTE(random_state=42)),

("model", LogisticRegression(
    max_iter=1000,
    random_state=42
))
])

print("\n Training Logistic Regression...")

logistic_pipeline.fit(x_train, y_train)
y_pred_lr = logistic_pipeline.predict(x_test)
y_prob_lr = logistic_pipeline.predict_proba(x_test) [:, 1]


precision_lr = precision_score( y_test, y_pred_lr, zero_division= 0)
recall_lr = recall_score( y_test, y_pred_lr, zero_division= 0)
roc_aus_lr = roc_auc_score( y_test, y_prob_lr)


print("\n Logistic Regression Results:")
print("-------------------------------")

print("Precision:", precision_lr)
print("Recall:", recall_lr)
print("ROCAUC:", roc_aus_lr)

print("\n Classification Report:")
print(classification_report(y_test, y_pred_lr, zero_division= 0))


print("\n ========================================")
print(" RANDOM FOREST")
print("===========================================")

random_forest_pipeline = Pipeline([

    ("smote", SMOTE(random_state=42)),
    ("model", RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight=None
    ))
])

print("\n Training Random Forest...")

random_forest_pipeline.fit(x_train, y_train)

y_pred_fr = random_forest_pipeline.predict(x_test)

y_prob_fr = random_forest_pipeline.predict_proba(x_test)[:, 1]


precision_fr = precision_score(y_test, y_pred_fr)
recall_fr = recall_score(y_test, y_pred_fr)
roc_aus_fr = roc_auc_score(y_test, y_prob_fr)


print("\n Random Forest Results:")
print("-------------------------")

print("Precision:", precision_fr)
print("Recall:", recall_fr)
print("ROC_AUC:", roc_aus_fr)

print("\n classification report:")
print(classification_report(y_test, y_pred_fr, zero_division= 0))



results = pd.DataFrame({
    "model": [
        "logistic regression", "random forest"
    ],

    "precision": [
        precision_lr, precision_fr
    ],

    "recall": [
        recall_lr, recall_fr
    ],

    "roc_auc": [
        roc_aus_lr, roc_aus_fr
    ],
})

print("\n========================================")
print(" MODEL COMPARISON ")
print("==========================================")

print(results)

cm_lr = confusion_matrix(y_test, y_pred_lr)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm_lr,
    annot=True,
    fmt="d",
    cmap="Blues"
)
plt.title("Logistic Regression - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

cm_rf = confusion_matrix(y_test, y_pred_fr)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm_rf,
    annot=True,
    fmt="d",
    cmap="Greens"
)

plt.title("Random Forest - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

results.to_csv(
    "model_results.csv",
    index=False
)

print("\n Results saved to model_results.csv ")


best_model = results.loc[
    results["ROC_AUC"].idxmax()
]

print("\n =================================")
print(" BEST MODEL ")
print("====================================")

print("Model:", best_model["Model"])
print("Precision:", best_model["Precision"])
print("Recall:", best_model["Recall"])
print("ROC-AUC", best_model["ROC_AUC"])

print("\n Fraud detection poject completed!")