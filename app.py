import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.load_data import load_acled_data
from src.clean_data import clean_acled_data
from src.feature_engg import create_features
from src.model_training import model
from src.evaluation_plots import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    print_classification_report
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(page_title="ACLED Conflict Prediction", layout="wide")

st.title("ACLED Conflict Analysis & Prediction Dashboard")
st.write("Analyze conflict trends (2016-2024) and predict **High Fatality Events** using machine learning.")

# ------------------------
# Sidebar - Load Data
# ------------------------
if st.sidebar.button("Load & Clean Data"):
    raw_df = load_acled_data()
    df = clean_acled_data(raw_df)
    st.session_state['df'] = df
    st.success("Dataset Loaded & Cleaned!")

# ------------------------
# If data loaded
# ------------------------
if 'df' in st.session_state:
    df = st.session_state['df']

    # Tabs for sections
    tab1, tab2, tab3 = st.tabs([" EDA", "Predict Event", " Model Performance"])

    # =====================
    # TAB 1: EDA
    # =====================
    with tab1:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(20))

        col1, col2 = st.columns(2)
        with col1:
            fatalities_by_year = df.groupby('year')['fatalities'].sum()
            fig, ax = plt.subplots()
            fatalities_by_year.plot(kind='line', marker='o', ax=ax)
            plt.title("Fatalities Over Time")
            plt.xlabel("Year")
            plt.ylabel("Total Fatalities")
            st.pyplot(fig)

        with col2:
            fig2, ax2 = plt.subplots()
            df['event_type'].value_counts().plot(kind='bar', color='skyblue', ax=ax2)
            plt.title("Event Type Distribution")
            plt.xticks(rotation=45, ha="right")
            st.pyplot(fig2)

        # -------------------------------
        # Correlation Matrix Heatmap
        # -------------------------------
        st.subheader("Correlation Matrix (Numerical Features)")

        numeric_df = df.select_dtypes(include='number')  # Only numeric columns
        corr = numeric_df.corr()

        fig_corr, ax_corr = plt.subplots(figsize=(10, 6))
        im = ax_corr.imshow(corr, cmap='coolwarm', aspect='auto')
        plt.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.04)
        ax_corr.set_xticks(range(len(corr.columns)))
        ax_corr.set_yticks(range(len(corr.columns)))
        ax_corr.set_xticklabels(corr.columns, rotation=45, ha='right')
        ax_corr.set_yticklabels(corr.columns)
        plt.title("Correlation Heatmap")
        st.pyplot(fig_corr)

    # =====================
    # TAB 2: PREDICTION
    # =====================
    with tab2:
        st.subheader("Predict High Fatality Event")

        # Create feature matrix
        X, y = create_features(df)

        # Extract categorical values from dataset for user selection
        event_type = st.selectbox("Event Type", sorted(df['event_type'].unique()))
        region = st.selectbox("Region", sorted(df['region'].unique()))
        country = st.selectbox("Country", sorted(df['country'].unique()))
        source_scale = st.selectbox("Source Scale", sorted(df['source_scale'].unique()))

        year = st.number_input("Year", min_value=2016, max_value=2025, value=2024)
        interaction = st.slider("Interaction Level", min_value=1, max_value=99, value=10)
        geo_precision = st.slider("Geo Precision", min_value=1, max_value=3, value=1)
        population_best = st.number_input("Population (Best Estimate)", min_value=0, value=1000)

        if st.button("Predict"):
            # Create a single row dataframe with all features
            input_dict = {
                'event_type': [event_type],
                'region': [region],
                'country': [country],
                'interaction': [interaction],
                'geo_precision': [geo_precision],
                'source_scale': [source_scale],
                'year': [year],
                'population_best': [population_best]
            }
            input_df = pd.DataFrame(input_dict)

            # Encode input_df with the same columns as X
            full_df = pd.concat([df[input_dict.keys()], input_df], axis=0)
            full_encoded = pd.get_dummies(
                full_df,
                columns=['event_type', 'region', 'country', 'source_scale'],
                drop_first=True
            )

            # Align with training columns
            full_encoded = full_encoded.reindex(columns=X.columns, fill_value=0)

            # Take last row (our new data)
            pred_input = full_encoded.tail(1)

            # Get prediction probability for High Fatality
            prob = model.predict_proba(pred_input)[0][1]

            # Lower threshold from 0.5 to 0.1
            threshold = 0.1
            pred = 1 if prob >= threshold else 0

            st.write(f"Prediction Probability of High Fatality Event: **{prob:.2f}**")
            if pred == 1:
                st.error("Prediction: **HIGH Fatality Event**")
            else:
                st.success("Prediction: **Low/No Fatality Event**")

    # =====================
    # TAB 3: MODEL PERFORMANCE
    # =====================
    with tab3:
        st.subheader("Model Performance Metrics")

        # Generate metrics only when needed
        X, y = create_features(df)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        # Accuracy & Classification Report
        st.write(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
        report = classification_report(y_test, y_pred)
        st.text(report)

        # Confusion Matrix
        st.write("### Confusion Matrix")
        fig_cm = plot_confusion_matrix(y_test, y_pred, model_name="Random Forest")
        st.pyplot(fig_cm)

        # ROC Curve
        st.write("### ROC Curve")
        fig_roc = plot_roc_curve(y_test, y_prob, model_name="Random Forest")
        st.pyplot(fig_roc)

        # Precision-Recall Curve
        st.write("### Precision-Recall Curve")
        fig_pr = plot_precision_recall_curve(y_test, y_prob, model_name="Random Forest")
        st.pyplot(fig_pr)
