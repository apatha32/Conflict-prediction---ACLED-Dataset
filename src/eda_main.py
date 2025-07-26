import pandas as pd
import matplotlib.pyplot as plt
from src.load_data import load_acled_data
from src.clean_data import clean_acled_data

def basic_eda(df_clean):
    """
    Perform basic EDA on the cleaned data.
    
    Args:
        df_clean (pd.DataFrame): The cleaned dataset.
    
    Returns:
        None
    """
    # 1. Summary statistics
    print(" Basic Summary Statistics:")
    print(df_clean.describe())

    # 2. Event type count
    print("\n Event Type Counts:")
    print(df_clean['event_type'].value_counts())

    # 3. Fatalities over time (Yearly)
    fatalities_by_year = df_clean.groupby('year')['fatalities'].sum()

    # Plot fatalities over time
    plt.figure(figsize=(10, 6))
    fatalities_by_year.plot(kind='line', marker='o')
    plt.title('Fatalities Over Time')
    plt.xlabel('Year')
    plt.ylabel('Total Fatalities')
    plt.grid(True)
    plt.show()

    # 4. Event Type distribution (Bar chart)
    event_type_counts = df_clean['event_type'].value_counts()

    # Plot event type distribution
    plt.figure(figsize=(10, 6))
    event_type_counts.plot(kind='bar', color='skyblue')
    plt.title('Event Type Distribution')
    plt.xlabel('Event Type')
    plt.ylabel('Frequency')
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.show()

# Load and clean data
df_raw = load_acled_data()
if df_raw is not None:
    df_clean = clean_acled_data(df_raw)
    # Perform basic EDA
    basic_eda(df_clean)
else:
    print("Data not loaded. EDA skipped.")
