import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from load_data import load_acled_data
from clean_data import clean_acled_data

def basic_eda(df_clean):
    """
    Perform basic EDA on the cleaned data including:
    - Summary stats
    - Event type counts
    - Fatalities trend
    - Event type distribution
    - Correlation heatmap for numeric features
    """
    # 1. Summary statistics
    print(" Basic Summary Statistics:")
    print(df_clean.describe())

    # 2. Event type count
    print("\n Event Type Counts:")
    print(df_clean['event_type'].value_counts())

    # 3. Fatalities over time (Yearly)
    fatalities_by_year = df_clean.groupby('year')['fatalities'].sum()
    plt.figure(figsize=(10, 6))
    fatalities_by_year.plot(kind='line', marker='o')
    plt.title('Fatalities Over Time')
    plt.xlabel('Year')
    plt.ylabel('Total Fatalities')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # 4. Event Type distribution (Bar chart)
    event_type_counts = df_clean['event_type'].value_counts()
    plt.figure(figsize=(10, 6))
    event_type_counts.plot(kind='bar', color='skyblue')
    plt.title('Event Type Distribution')
    plt.xlabel('Event Type')
    plt.ylabel('Frequency')
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # 5. Correlation matrix heatmap (NEW)
    numeric_df = df_clean.select_dtypes(include=['int64', 'float64'])
    corr = numeric_df.corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Correlation Matrix (Numeric Features)')
    plt.tight_layout()
    plt.show()

# Load and clean data
df_raw = load_acled_data()
if df_raw is not None:
    df_clean = clean_acled_data(df_raw)
    basic_eda(df_clean)
else:
    print("Data not loaded. EDA skipped.")
