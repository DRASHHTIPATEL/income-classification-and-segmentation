from __future__ import annotations

import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

from data_load import load_raw_data, clean_dataframe, WEIGHT_COL


def infer_feature_types(df: pd.DataFrame):
    drop_cols = {"label", "target", WEIGHT_COL}
    feature_cols = [c for c in df.columns if c not in drop_cols]
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]
    return feature_cols, numeric_cols, categorical_cols


def build_preprocessor(numeric_cols, categorical_cols):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols),
    ])


def weighted_metrics(y_true, y_prob, y_pred, weights):
    return {
        "weighted_auc": float(roc_auc_score(y_true, y_prob, sample_weight=weights)),
        "weighted_f1": float(f1_score(y_true, y_pred, sample_weight=weights)),
        "weighted_precision": float(precision_score(y_true, y_pred, sample_weight=weights, zero_division=0)),
        "weighted_recall": float(recall_score(y_true, y_pred, sample_weight=weights, zero_division=0)),
    }


def choose_best_threshold(y_true, y_prob, weights):
    thresholds = np.linspace(0.05, 0.95, 19)
    best_t = 0.5
    best_f1 = -1.0
    for t in thresholds:
        preds = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, preds, sample_weight=weights)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return float(best_t)


def train_and_evaluate(model, preprocessor, X_train, y_train, w_train, X_val, y_val, w_val):
    pipeline = Pipeline([
        ("prep", preprocessor),
        ("model", model),
    ])

    pipeline.fit(X_train, y_train, model__sample_weight=w_train)
    probs = pipeline.predict_proba(X_val)[:, 1]
    best_t = choose_best_threshold(y_val, probs, w_val)
    preds = (probs >= best_t).astype(int)
    metrics = weighted_metrics(y_val, probs, preds, w_val)
    return pipeline, best_t, metrics


def main():
    df = clean_dataframe(load_raw_data())
    df = df.dropna(subset=[WEIGHT_COL]).reset_index(drop=True)

    feature_cols, numeric_cols, categorical_cols = infer_feature_types(df)

    X = df[feature_cols]
    y = df["target"].astype(int).values
    w = df[WEIGHT_COL].astype(float).values

    X_train, X_val, y_train, y_val, w_train, w_val = train_test_split(
        X, y, w, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    lr_model = LogisticRegression(max_iter=2000)
    lr_pipe, lr_t, lr_metrics = train_and_evaluate(
        lr_model, preprocessor, X_train, y_train, w_train, X_val, y_val, w_val
    )

    sgd_model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-5,
        max_iter=2000,
        tol=1e-3,
        random_state=42,
    )
    sgd_pipe, sgd_t, sgd_metrics = train_and_evaluate(
        sgd_model, preprocessor, X_train, y_train, w_train, X_val, y_val, w_val
    )

    print("Logistic Regression:", lr_metrics, "threshold=", lr_t)
    print("SGDClassifier:", sgd_metrics, "threshold=", sgd_t)

    if sgd_metrics["weighted_auc"] >= lr_metrics["weighted_auc"]:
        name, pipe, threshold, metrics = "sgd", sgd_pipe, sgd_t, sgd_metrics
    else:
        name, pipe, threshold, metrics = "lr", lr_pipe, lr_t, lr_metrics

    joblib.dump(
        {"model": pipe, "threshold": threshold, "metrics": metrics},
        f"models/best_model_{name}.joblib",
    )

    print(f"Saved models/best_model_{name}.joblib")


if __name__ == "__main__":
    main()