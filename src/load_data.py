import pandas as pd
import os

def load_acled_data(filepath=None):
    """
    Loads the ACLED dataset and returns a pandas DataFrame.

    Args:
        filepath (str): path to the dataset CSV file

    Returns:
        pd.DataFrame: loaded dataset
    """
    if filepath is None:
        filepath = os.path.join(os.path.dirname(__file__), '../data/acled_subsaharan_conflict_2016_2024.csv')

    try:
        df = pd.read_csv(filepath, encoding='utf-8', delimiter=';', on_bad_lines='skip', engine='python')
        print(f" Loaded ACLED data with {df.shape[0]:,} rows and {df.shape[1]} columns.")
        return df
    except FileNotFoundError:
        print(f" File not found at path: {filepath}")
        return None
    except Exception as e:
        print(f"Failed to load data: {e}")
        return None
