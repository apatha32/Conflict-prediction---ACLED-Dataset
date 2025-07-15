import pandas as pd

def clean_acled_data(df_raw):
    """
    Cleans and preprocesses the raw ACLED data.

    Args:
        df_raw (pd.DataFrame): Raw ACLED dataset

    Returns:
        pd.DataFrame: Cleaned dataset
    """
    df = df_raw.copy()

    # 1. Convert event_date to datetime
    df['event_date'] = pd.to_datetime(df['event_date'], errors='coerce')

    # 2. Drop unnecessary columns
    drop_cols = ['notes', 'tags', 'timestamp', 'assoc_actor_1']
    df.drop(columns=[col for col in drop_cols if col in df.columns], inplace=True)

    # 3. Drop duplicates
    df.drop_duplicates(inplace=True)

    # 4. Remove rows with missing key values
    df = df.dropna(subset=['event_date', 'latitude', 'longitude'])

    # 5. Reset index
    df.reset_index(drop=True, inplace=True)

    print(f" Cleaned dataset: {df.shape[0]:,} rows, {df.shape[1]} columns")
    return df
