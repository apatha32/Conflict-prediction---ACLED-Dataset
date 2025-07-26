import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from src.load_data import load_acled_data
from src.clean_data import clean_acled_data
from src.feature_engg import create_features
from src.evaluation_plots import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    print_classification_report
)

# Step 1: Load feature matrix and target
raw_df = load_acled_data()
cleaned_df = clean_acled_data(raw_df)
X, y = create_features(cleaned_df)

# Step 2: Split data into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Step 4: Predict
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]  # for ROC and PR

# Step 5: Evaluate
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.2f}")
print_classification_report(y_test, y_pred)
plot_confusion_matrix(y_test, y_pred, model_name="Random Forest")
plot_roc_curve(y_test, y_prob, model_name="Random Forest")
plot_precision_recall_curve(y_test, y_prob, model_name="Random Forest")
