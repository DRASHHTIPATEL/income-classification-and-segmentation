import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score

from data_load import load_raw_data, clean_dataframe, WEIGHT_COL


def weighted_confusion(y_true, y_pred, w):
    tn = w[(y_true == 0) & (y_pred == 0)].sum()
    fp = w[(y_true == 0) & (y_pred == 1)].sum()
    fn = w[(y_true == 1) & (y_pred == 0)].sum()
    tp = w[(y_true == 1) & (y_pred == 1)].sum()
    return tn, fp, fn, tp


def main():
    df = clean_dataframe(load_raw_data())
    df = df.dropna(subset=[WEIGHT_COL]).reset_index(drop=True)

    drop_cols = {"label", "target", WEIGHT_COL}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols]
    y = df["target"].astype(int).values
    w = df[WEIGHT_COL].astype(float).values

    X_train, X_val, y_train, y_val, w_train, w_val = train_test_split(
        X, y, w, test_size=0.2, random_state=42, stratify=y
    )

    bundle = joblib.load("models/best_model_lr.joblib")
    model = bundle["model"]
    threshold = bundle["threshold"]

    prob = model.predict_proba(X_val)[:, 1]
    pred = (prob >= threshold).astype(int)

    auc = roc_auc_score(y_val, prob, sample_weight=w_val)
    tn, fp, fn, tp = weighted_confusion(y_val, pred, w_val)

    print("Weighted AUC:", auc)
    print("Threshold:", threshold)
    print("Weighted Confusion (TN, FP, FN, TP):", tn, fp, fn, tp)

    fpr, tpr, _ = roc_curve(y_val, prob, sample_weight=w_val)
    plt.figure()
    plt.plot(fpr, tpr)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (weighted)")
    plt.grid(True)
    plt.savefig("outputs/roc_curve.png", dpi=200)

    prec, rec, _ = precision_recall_curve(y_val, prob, sample_weight=w_val)
    plt.figure()
    plt.plot(rec, prec)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (weighted)")
    plt.grid(True)
    plt.savefig("outputs/pr_curve.png", dpi=200)

    print("Saved outputs/roc_curve.png and outputs/pr_curve.png")


if __name__ == "__main__":
    main()