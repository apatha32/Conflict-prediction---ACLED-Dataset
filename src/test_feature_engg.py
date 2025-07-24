from load_data import load_acled_data
from clean_data import clean_acled_data
from feature_engg import create_features

# Step 1: Load and clean data
df_raw = load_acled_data()
df_cleaned = clean_acled_data(df_raw)

# Step 2: Create features and target
X, y = create_features(df_cleaned)

# Step 3: Output results
print("\n Feature engineering completed.")
print(f" Feature matrix shape: {X.shape}")
print(f" Target distribution:\n{y.value_counts()}")
print(f" Sample features:\n{X.head()}")
