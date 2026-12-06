import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from app.core.evaluation import predict_with_bundle, serialize_model_bundle
from app.core.models import train_and_evaluate_models
from app.core.preprocessing import prepare_modeling_data, validate_and_detect_target
from app.core.profiling import profile_dataset
from app.core.utils import DatasetValidationError, load_and_validate_csv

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
Dataset Validation & Profiling
      ↓
Target & Task Detection
      ↓
Leakage-Free Preprocessing
      ↓
Multi-Model Training & CV
      ↓
Evaluation & Model Selection
      ↓
Inference & Model Export
""")

st.header("Scalability Features")

st.write("""
- Supports multiple datasets
- Handles classification and regression
- Modular ML pipeline
- Memory-safe sampling and cardinality capping
- Leakage-free scikit-learn pipelines
- Exportable joblib model bundles
""")

uploaded_file = st.file_uploader(
    "Upload your dataset (CSV format)",
    type="csv",
)

if uploaded_file is not None:
    try:
        df, load_warnings = load_and_validate_csv(uploaded_file)
    except DatasetValidationError as exc:
        st.error(f"Dataset validation failed: {exc}")
        df = None
        load_warnings = []

    if df is not None:
        for warn in load_warnings:
            st.warning(warn)

        profile = profile_dataset(df)

        st.header("Dataset Preview")
        st.dataframe(df.head())

        st.header("Dataset Information")
        st.write("Rows:", profile.n_rows)
        st.write("Columns:", profile.n_cols)
        st.write("Duplicate Rows:", profile.duplicate_rows)
        st.write("Total Missing Cells:", profile.total_missing)

        st.subheader("Column Profile")
        st.dataframe(profile.column_summary)

        if not profile.numeric_summary.empty:
            st.subheader("Numeric Summary (describe)")
            st.dataframe(profile.numeric_summary)

        st.header("AI Dataset Insights")
        for insight in profile.insights:
            st.info(insight)

        st.header("Dataset Visualization")
        if profile.numeric_columns:
            selected_column = st.selectbox(
                "Select Numeric Column",
                profile.numeric_columns,
            )
            fig, ax = plt.subplots()
            df[selected_column].dropna().hist(ax=ax)
            ax.set_title(f"Distribution of {selected_column}")
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.warning("No numeric columns available for visualization.")

        st.header("Target Selection")
        target_column = st.selectbox(
            "Select Target Column",
            list(df.columns),
            index=None,
            placeholder="Choose a target column...",
        )

        if target_column is None:
            st.info("Please select a target column above to detect the task and train models.")
        else:
            task_choice = st.radio(
                "Task Mode",
                ["Auto-detect", "Classification", "Regression"],
                horizontal=True,
            )
            task_override = None if task_choice == "Auto-detect" else task_choice

            prelim_target = validate_and_detect_target(
                df,
                target_column=target_column,
                profile=profile,
                task_override=task_override,
                allow_override=False,
            )

            allow_override = False
            if prelim_target.warnings:
                for w in prelim_target.warnings:
                    st.warning(w)
                if prelim_target.requires_override:
                    allow_override = st.checkbox(
                        "Override target warning and proceed with training",
                        value=False,
                    )

            target_check = validate_and_detect_target(
                df,
                target_column=target_column,
                profile=profile,
                task_override=task_override,
                allow_override=allow_override,
            )

            st.header("Task Detection")
            if target_check.blocking_errors:
                for err in target_check.blocking_errors:
                    st.error(err)
            elif not target_check.is_valid:
                st.info("Confirm the override checkbox above to proceed with this target configuration.")
            else:
                st.success(f"{target_check.task_type} Problem Detected")
                for note in target_check.notes:
                    st.info(note)

                run_key = (
                    getattr(uploaded_file, "name", "uploaded.csv"),
                    getattr(uploaded_file, "size", len(df)),
                    target_column,
                    target_check.task_type,
                    allow_override,
                )

                if st.session_state.get("last_run_key") != run_key:
                    with st.spinner("Preparing data and training candidate models..."):
                        try:
                            prepared = prepare_modeling_data(
                                df,
                                target_column=target_column,
                                profile=profile,
                                task_override=task_override,
                                allow_override=allow_override,
                            )
                            suite = train_and_evaluate_models(prepared)
                            st.session_state["last_run_key"] = run_key
                            st.session_state["last_suite"] = suite
                            st.session_state["last_error"] = None
                        except Exception as exc:
                            st.session_state["last_run_key"] = run_key
                            st.session_state["last_suite"] = None
                            st.session_state["last_error"] = str(exc)

                train_error = st.session_state.get("last_error")
                suite = st.session_state.get("last_suite")

                if train_error:
                    st.error(f"Modeling failed: {train_error}")
                elif suite is not None:
                    st.header("Preprocessing Summary")
                    st.write(
                        f"Rows used: {suite.n_rows_used:,} "
                        f"(Train: {suite.n_train:,}, Test: {suite.n_test:,})"
                    )
                    st.write(
                        f"Missing feature values before preprocessing: {suite.missing_before_total} "
                        f"→ after preprocessing: {suite.missing_after_total}"
                    )
                    for note in suite.notes:
                        st.info(note)

                    st.header("Recommended Models")
                    for rec in suite.recommendations:
                        st.write(f"- {rec}")

                    st.header("Model Comparison & Selection")
                    st.dataframe(suite.comparison_df)
                    st.success(f"Best Model: {suite.best_model_name}")
                    st.write(suite.selection_explanation)

                    st.header("Model Performance")
                    if suite.task_type == "Classification":
                        m = suite.best_metrics
                        st.write("Accuracy:", round(m["accuracy"], 4))
                        st.write("Precision (weighted):", round(m["precision_weighted"], 4))
                        st.write("Recall (weighted):", round(m["recall_weighted"], 4))
                        st.write("F1 (weighted):", round(m["f1_weighted"], 4))
                        if "f1_macro" in m:
                            st.write("F1 (macro):", round(m["f1_macro"], 4))
                        st.subheader("Confusion Matrix")
                        cm_df = pd.DataFrame(
                            m["confusion_matrix"],
                            index=[f"Actual: {lbl}" for lbl in m["class_labels"]],
                            columns=[f"Pred: {lbl}" for lbl in m["class_labels"]],
                        )
                        st.dataframe(cm_df)
                    else:
                        m = suite.best_metrics
                        st.write("MAE:", round(m["mae"], 4))
                        st.write("MSE:", round(m["mse"], 4))
                        st.write("RMSE:", round(m["rmse"], 4))
                        st.write("R²:", round(m["r2"], 4))

                    st.header("Feature Importance")
                    if not suite.feature_importance_df.empty:
                        st.dataframe(suite.feature_importance_df)
                    else:
                        st.info("Feature importance could not be computed for this model.")

                    st.header("Model Export & Prediction")
                    model_bytes = serialize_model_bundle(suite.bundle)
                    st.download_button(
                        label="Download Trained Pipeline (.joblib)",
                        data=model_bytes,
                        file_name=f"{target_column}_{suite.best_model_name}.joblib",
                        mime="application/octet-stream",
                    )

                    st.subheader("Predict on a Single Row")
                    with st.form("single_prediction_form"):
                        row_inputs = {}
                        for col_name, col_meta in suite.bundle["schema"].items():
                            if col_meta["kind"] == "numeric":
                                row_inputs[col_name] = st.number_input(
                                    col_name,
                                    value=float(col_meta["default"]),
                                )
                            elif col_meta["kind"] == "datetime":
                                row_inputs[col_name] = st.text_input(
                                    f"{col_name} (datetime)",
                                    value=str(col_meta["default"]),
                                )
                            else:
                                opts = col_meta.get("options") or [str(col_meta["default"])]
                                default_val = str(col_meta["default"])
                                idx = opts.index(default_val) if default_val in opts else 0
                                row_inputs[col_name] = st.selectbox(
                                    col_name,
                                    options=opts,
                                    index=idx,
                                )
                        submitted = st.form_submit_button("Predict Single Row")
                        if submitted:
                            single_df = pd.DataFrame([row_inputs])
                            pred_out = predict_with_bundle(suite.bundle, single_df)
                            st.write("Prediction Result:")
                            st.dataframe(pred_out)

                    st.subheader("Batch Prediction (CSV Upload)")
                    pred_file = st.file_uploader(
                        "Upload CSV with feature columns for prediction",
                        type="csv",
                        key="batch_pred_uploader",
                    )
                    if pred_file is not None:
                        try:
                            new_df = pd.read_csv(pred_file)
                            preds_df = predict_with_bundle(suite.bundle, new_df)
                            combined = pd.concat([new_df, preds_df], axis=1)
                            st.dataframe(combined.head(50))
                        except Exception as exc:
                            st.error(f"Prediction failed: {exc}")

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
