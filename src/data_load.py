from __future__ import annotations
import pandas as pd

DATA_PATH = "data/census-bureau.data"
COLS_PATH = "data/census-bureau.columns"

LABEL_COL = "label"
WEIGHT_COL = "weight"

def load_columns(cols_path: str = COLS_PATH) -> list[str]:
    cols = []
    with open(cols_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line:
                cols.append(line)
    return cols

def load_raw_data(data_path: str = DATA_PATH, cols_path: str = COLS_PATH) -> pd.DataFrame:
    cols = load_columns(cols_path)
    df = pd.read_csv(data_path, header=None, names=cols, sep=",", engine="python")
    return df

def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    # Strip whitespace from string columns
    for c in df.columns:
        if df[c].dtype == "object":
            df[c] = df[c].astype(str).str.strip()

    # Standardize label -> target (1 if >50k)
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()
    df["target"] = (df[LABEL_COL] == "50000+.").astype(int)

    # Convert weight to numeric
    df[WEIGHT_COL] = pd.to_numeric(df[WEIGHT_COL], errors="coerce")

    return df