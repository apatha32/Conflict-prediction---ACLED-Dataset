from load_data import load_acled_data

df_raw = load_acled_data()

if df_raw is not None:
    print(df_raw.head())
else:
    print(" DataFrame is empty or failed to load.")
