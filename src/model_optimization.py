
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from load_data import load_acled_data
from clean_data import clean_acled_data
from feature_engg import create_features
from evaluation_plots import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    print_classification_report
)

# 1. Load and prepare data
print("\n=== Loading and preparing data ===")
raw_df = load_acled_data()
cleaned_df = clean_acled_data(raw_df)
X, y = create_features(cleaned_df)

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. RandomForest with class balancing
print("\n=== Training Balanced Random Forest ===")
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight='balanced',  # handles imbalance
    n_jobs=-1
)
model.fit(X_train, y_train)

# 4. Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# 5. Evaluation
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.2f}")
print_classification_report(y_test, y_pred)
plot_confusion_matrix(y_test, y_pred, model_name="Balanced Random Forest")
plot_roc_curve(y_test, y_prob, model_name="Balanced Random Forest")
plot_precision_recall_curve(y_test, y_prob, model_name="Balanced Random Forest")

# 6. Feature Importance
importances = model.feature_importances_
indices = importances.argsort()[::-1]
top_n = 15

plt.figure(figsize=(10, 6))
plt.title("Top 15 Feature Importances")
plt.bar(range(top_n), importances[indices[:top_n]], align='center')
plt.xticks(range(top_n), X.columns[indices[:top_n]], rotation=90)
plt.tight_layout()
plt.show()

# 7. Save predictions to CSV
predictions_df = X_test.copy()
predictions_df['actual'] = y_test
predictions_df['predicted'] = y_pred
predictions_df['probability_high_fatality'] = y_prob
predictions_df.to_csv("predictions_output.csv", index=False)
print("\nPredictions saved to predictions_output.csv")
