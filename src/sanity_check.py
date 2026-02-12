from data_load import load_raw_data, clean_dataframe, WEIGHT_COL

def main():
    df = clean_dataframe(load_raw_data())
    print("Shape:", df.shape)
    print("Columns:", len(df.columns))
    print(df.head(3))

    print("\nTarget distribution:")
    print(df["target"].value_counts(dropna=False))

    print("\nWeight stats:")
    print(df[WEIGHT_COL].describe())

if __name__ == "__main__":
    main()