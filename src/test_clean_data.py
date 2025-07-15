from load_data import load_acled_data
from clean_data import clean_acled_data


# Load raw data
df_raw = load_acled_data()

if df_raw is not None and not df_raw.empty:
    # Clean the data
    df_clean = clean_acled_data(df_raw)

    # Preview cleaned data
    print(df_clean.head())
    print("\nCleaned Data Summary:")
    print(df_clean.info())
else:
    print("Failed to load raw data. Cleaning skipped.")
