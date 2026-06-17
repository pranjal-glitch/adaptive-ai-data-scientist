import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_squared_error

st.sidebar.title("Adaptive AI DS")

st.sidebar.write("""
This system automatically:
- Analyzes datasets
- Detects ML tasks
- Recommends ML models
- Performs preprocessing analysis
- Trains ML pipelines
- Evaluates performance
""")

st.title("Adaptive AI Data Scientist")

st.header("Industrial Applications")

st.write("""
This adaptive AI system can be used in:

- Healthcare prediction systems
- Fraud detection
- Financial analytics
- Customer analytics
- Sales forecasting
- Manufacturing analytics
- Education analytics
""")

st.header("System Architecture")

st.text("""
Dataset Upload
      ↓
Dataset Analysis
      ↓
Task Detection
      ↓
Model Recommendation
      ↓
Preprocessing
      ↓
Model Training
      ↓
Evaluation
      ↓
Insights Generation
""")

st.header("Scalability Features")

st.write("""
- Supports multiple datasets
- Handles classification and regression
- Modular ML pipeline
- Extendable architecture
- Future cloud integration possible
- Can integrate deep learning later
""")

uploaded_file = st.file_uploader(
    "Upload your dataset (CSV format)",
    type="csv"
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.header("Dataset Preview")

    st.dataframe(df.head())

    st.header("Dataset Information")

    rows, cols = df.shape

    st.write("Rows:", rows)
    st.write("Columns:", cols)

    st.write("Column Names")
    st.write(df.columns)

    st.write("Data Types")
    st.write(df.dtypes)

    st.write("Missing Values")
    st.write(df.isnull().sum())

    st.header("AI Dataset Insights")

    missing_values = df.isnull().sum().sum()

    if missing_values > 0:

        st.warning(
            f"This dataset contains {missing_values} missing values. "
            "Data preprocessing is recommended."
        )

    else:

        st.success(
            "No missing values detected."
        )

    if rows > 10000:

        st.info(
            "Large dataset detected. Training may take longer."
        )

    else:

        st.info(
            "Small-to-medium dataset detected."
        )

    st.header("Dataset Visualization")

    numeric_columns = df.select_dtypes(
        include=['float64', 'int64']
    ).columns

    if len(numeric_columns) > 0:

        selected_column = st.selectbox(
            "Select Numeric Column",
            numeric_columns
        )

        fig, ax = plt.subplots()

        df[selected_column].hist(ax=ax)

        ax.set_title(f"Distribution of {selected_column}")

        st.pyplot(fig)

    else:

        st.warning(
            "No numeric columns available for visualization."
        )

    st.header("Target Selection")

    target_column = st.selectbox(
        "Select Target Column",
        df.columns
    )

    st.header("Task Detection")

    if df[target_column].dtype == "object":

        problem_type = "Classification"

    elif df[target_column].nunique() < 10:

        problem_type = "Classification"

    else:

        problem_type = "Regression"

    st.success(f"{problem_type} Problem Detected")

    st.header("Recommended Models")

    if problem_type == "Classification":

        st.write("""
        - Random Forest Classifier
        - Logistic Regression
        - Decision Tree Classifier
        """)

    else:

        st.write("""
        - Linear Regression
        - Random Forest Regressor
        - XGBoost Regressor
        """)

    st.header("Preprocessing Suggestions")

    if missing_values > 0:

        st.write("""
        - Handle missing values
        - Normalize numeric columns
        - Encode categorical columns
        - Remove outliers if needed
        """)

    else:

        st.write("""
        Dataset looks relatively clean.
        Feature engineering can still improve performance.
        """)

    numeric_df = df.select_dtypes(
        include=['int64', 'float64']
    )

    numeric_df = numeric_df.dropna()

    if target_column in numeric_df.columns:

        X = numeric_df.drop(columns=[target_column])

        Y = numeric_df[target_column]

        X_train, X_test, Y_train, Y_test = train_test_split(
            X,
            Y,
            test_size=0.2,
            random_state=42
        )

        if problem_type == "Classification":

            model = RandomForestClassifier()

            model.fit(X_train, Y_train)

            predictions = model.predict(X_test)

            accuracy = accuracy_score(
                Y_test,
                predictions
            )

            st.header("Model Performance")

            st.write("Accuracy:", accuracy)

            if accuracy > 0.8:

                st.success(
                    "Model performance is very good."
                )

            elif accuracy > 0.6:

                st.warning(
                    "Model performance is moderate."
                )

            else:

                st.error(
                    "Model performance is poor."
                )

            feature_importance = pd.DataFrame({
                'Feature': X.columns,
                'Importance': model.feature_importances_
            })

            feature_importance = feature_importance.sort_values(
                by='Importance',
                ascending=False
            )

            st.header("Feature Importance")

            st.dataframe(feature_importance)

        else:

            model = LinearRegression()

            model.fit(X_train, Y_train)

            predictions = model.predict(X_test)

            mse = mean_squared_error(
                Y_test,
                predictions
            )

            st.header("Model Performance")

            st.write("Mean Squared Error:", mse)

            if mse < 100:

                st.success(
                    "Regression model performance is very good."
                )

            else:

                st.warning(
                    "Regression model performance can be improved."
                )

    else:

        st.error(
            "Target column must be numeric for current ML pipeline."
        )

st.header("Future Scope")

st.write("""
Future Improvements:
- Deep Learning integration
- Cloud deployment
- Real-time analytics
- NLP-based dataset interaction
- Advanced AutoML
- AI chatbot integration
- Interactive dashboards
""")