from __future__ import annotations
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from data_load import load_raw_data, clean_dataframe, WEIGHT_COL


def infer_feature_types(df: pd.DataFrame):
    drop_cols = {"label", "target", WEIGHT_COL}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    return feature_cols, numeric_cols, categorical_cols


def build_preprocessor(numeric_cols, categorical_cols):
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", num_pipe, numeric_cols),
        ("cat", cat_pipe, categorical_cols),
    ])


def weighted_mean(x: pd.Series, w: pd.Series) -> float:
    return float((x * w).sum() / w.sum())


def weighted_mode(s: pd.Series, w: pd.Series) -> str:
    tmp = pd.DataFrame({"val": s.astype(str), "w": w})
    agg = tmp.groupby("val")["w"].sum().sort_values(ascending=False)
    return str(agg.index[0])


def main():
    df = clean_dataframe(load_raw_data())
    df = df.dropna(subset=[WEIGHT_COL]).reset_index(drop=True)

    feature_cols, numeric_cols, categorical_cols = infer_feature_types(df)

    X = df[feature_cols].copy()
    y = df["target"].astype(int).values
    w = df[WEIGHT_COL].astype(float).values

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    X_enc = preprocessor.fit_transform(X)

    svd = TruncatedSVD(n_components=35, random_state=42)
    X_svd = svd.fit_transform(X_enc)

    results = []
    best_k = None
    best_score = -1

    for k in range(3, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_svd)

        score = silhouette_score(X_svd, labels)
        results.append((k, score))

        if score > best_score:
            best_score = score
            best_k = k

    print("Silhouette scores (higher is better):")
    for k, sc in results:
        print(f"K={k}: {sc:.4f}")
    print(f"\nChosen K = {best_k} (best silhouette = {best_score:.4f})")

    km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    clusters = km.fit_predict(X_svd)

    out = df[feature_cols + ["target", WEIGHT_COL]].copy()
    out["cluster"] = clusters
    out.to_csv("outputs/segmentation_with_clusters.csv", index=False)

    profile_rows = []
    for c in sorted(out["cluster"].unique()):
        sub = out[out["cluster"] == c].copy()
        sub_w = sub[WEIGHT_COL]

        row = {
            "cluster": int(c),
            "weighted_population": float(sub_w.sum()),
            "population_pct": float(sub_w.sum() / out[WEIGHT_COL].sum()),
            "income_gt50k_rate_weighted": float((sub["target"] * sub_w).sum() / sub_w.sum())
        }

        for col in numeric_cols:
            row[f"{col}_weighted_mean"] = weighted_mean(sub[col].astype(float), sub_w)

        for col in categorical_cols:
            row[f"{col}_weighted_mode"] = weighted_mode(sub[col], sub_w)

        profile_rows.append(row)

    profile_df = pd.DataFrame(profile_rows).sort_values("weighted_population", ascending=False)
    profile_df.to_csv("outputs/cluster_profiles.csv", index=False)

    print("\nSaved:")
    print("outputs/segmentation_with_clusters.csv")
    print("outputs/cluster_profiles.csv")


if __name__ == "__main__":
    main()