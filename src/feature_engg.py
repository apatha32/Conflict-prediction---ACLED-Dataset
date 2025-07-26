import pandas as pd
import os
from src.clean_data import clean_acled_data
from src.load_data import load_acled_data

def create_features(df):
    """
    Create features and binary target variable for classification.
    
    Args:
        df (pd.DataFrame): Cleaned ACLED dataset
    
    Returns:
        X (pd.DataFrame): Feature matrix
        y (pd.Series): Binary target variable
    """
    # 1. Create target: high_fatality (1 if fatalities >= 5)
    df['high_fatality'] = df['fatalities'].apply(lambda x: 1 if x >= 5 else 0)

    # 2. Select relevant features
    features = [
        'event_type', 'region', 'country', 'interaction',
        'geo_precision', 'source_scale', 'year', 'population_best'
    ]
    df_selected = df[features + ['high_fatality']].dropna()

    # 3. Encode categorical variables using get_dummies
    df_encoded = pd.get_dummies(df_selected, columns=['event_type', 'region', 'country', 'source_scale'], drop_first=True)

    # 4. Separate features and target
    X = df_encoded.drop('high_fatality', axis=1)
    y = df_encoded['high_fatality']

    return X, y

if __name__ == "__main__":
    raw_df = load_acled_data()
    cleaned_df = clean_acled_data(raw_df)
    
    X, y = create_features(cleaned_df)
    
    print("Features and target created:")
    print(f"X shape: {X.shape}")
    print(f"y value counts:\n{y.value_counts()}")
