
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Combined Cyber Threat Detection",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Combined Cyber Threat Detection System")
st.caption(
    "AI-powered Network Intrusion Detection using Two-Stage Machine Learning"
)

# ==========================================
# MODEL CONFIGURATION
# ==========================================

BINARY_MODEL_PATH = "models/extra_trees_threshold_candidate.pkl"
MULTICLASS_MODEL_PATH = "models/multiclass/extra_trees_multiclass.pkl"

THRESHOLD = 0.40

# ==========================================
# LOAD MODELS
# ==========================================

@st.cache_resource
def load_models():
    binary_model = joblib.load(BINARY_MODEL_PATH)
    multiclass_model = joblib.load(MULTICLASS_MODEL_PATH)
    return binary_model, multiclass_model


try:
    binary_model, multiclass_model = load_models()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

BINARY_FEATURES = list(binary_model.feature_names_in_)
MULTICLASS_FEATURES = list(multiclass_model.feature_names_in_)

# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_records(data):

    X_binary = data[BINARY_FEATURES]
    X_multiclass = data[MULTICLASS_FEATURES]

    probabilities = binary_model.predict_proba(X_binary)

    classes = list(binary_model.classes_)
    anomaly_index = classes.index("anomaly")

    anomaly_probabilities = probabilities[:, anomaly_index]

    stage1_predictions = [
        "anomaly" if p >= THRESHOLD else "normal"
        for p in anomaly_probabilities
    ]

    final_results = []

    anomaly_positions = [
        i for i, prediction in enumerate(stage1_predictions)
        if prediction == "anomaly"
    ]

    stage2_predictions = {}
    stage2_confidences = {}

    if anomaly_positions:

        anomaly_data = X_multiclass.iloc[anomaly_positions]

        predictions = multiclass_model.predict(anomaly_data)
        stage2_probs = multiclass_model.predict_proba(anomaly_data)

        for position, prediction, probs in zip(
            anomaly_positions, predictions, stage2_probs
        ):
            stage2_predictions[position] = prediction
            stage2_confidences[position] = float(probs.max())

    for i, stage1_prediction in enumerate(stage1_predictions):

        anomaly_probability = float(anomaly_probabilities[i])

        stage1_confidence = (
            anomaly_probability
            if stage1_prediction == "anomaly"
            else 1 - anomaly_probability
        )

        if stage1_prediction == "normal":

            stage2_prediction = "Not Run"
            stage2_confidence = 0.0
            final_prediction = "Normal"

        else:

            stage2_prediction = stage2_predictions[i]
            stage2_confidence = stage2_confidences[i]

            if stage2_prediction == "Normal":
                final_prediction = "Anomaly - Family Uncertain"
            else:
                final_prediction = stage2_prediction

        final_results.append({
            "Stage1_Prediction": stage1_prediction,
            "Stage1_Anomaly_Probability": round(anomaly_probability, 4),
            "Stage1_Confidence": round(stage1_confidence, 4),
            "Stage2_Prediction": stage2_prediction,
            "Stage2_Confidence": round(stage2_confidence, 4),
            "Final_Prediction": final_prediction
        })

    return pd.DataFrame(final_results)


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🛡️ Navigation")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Single Prediction",
        "Batch Detection",
        "EDA & Analysis",
        "Model Performance",
        "Model Information"
    ]
)

st.sidebar.divider()
st.sidebar.success("Binary Model: Loaded")
st.sidebar.success("Multiclass Model: Loaded")
st.sidebar.info(f"Stage 1 Threshold: {THRESHOLD}")

# ==========================================
# OVERVIEW
# ==========================================

if page == "Overview":

    st.header("System Overview")

    st.markdown("""
    This application uses a two-stage machine learning architecture
    to detect network intrusions using the NSL-KDD dataset.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Detection Stages", "2")
    col2.metric("Input Features", "41")
    col3.metric("Attack Families", "4")

    st.subheader("Detection Architecture")

    st.markdown("""
    **Stage 1: Binary Classification**

    Identifies network traffic as Normal or Anomaly.

    ↓

    **Stage 2: Multiclass Classification**

    Classifies detected anomalies into:

    - DoS (Denial of Service)
    - Probe
    - R2L (Remote to Local)
    - U2R (User to Root)

    If Stage 2 predicts Normal for an anomaly routed by Stage 1,
    the application reports Anomaly - Family Uncertain.
    """)

    st.subheader("Model Performance on NSL-KDD Official Test Set")

    col1, col2 = st.columns(2)

    col1.metric("Stage 1 Accuracy", "80.70%")
    col2.metric("End-to-End Accuracy", "76.02%")

    st.caption(
        "Exploratory evaluation results from previous experiments. "
        "The official test set was used during model experimentation."
    )

# ==========================================
# SINGLE PREDICTION
# ==========================================

elif page == "Single Prediction":

    st.header("Single Threat Prediction")

    st.write(
        "Enter network traffic details to detect whether it is Normal or an Attack."
    )

    @st.cache_data
    def load_category_options():

        train_data = pd.read_csv(
            "data/nsl-kdd/KDDTrain_multiclass.csv"
        )

        return {
            col: sorted(
                train_data[col].dropna().astype(str).unique().tolist()
            )
            for col in ["protocol_type", "service", "flag"]
        }

    category_options = load_category_options()
    record = {}

    with st.form("single_prediction_form"):

        st.subheader("Network Traffic Features")

        columns = st.columns(2)

        for i, feature in enumerate(BINARY_FEATURES):

            with columns[i % 2]:

                if feature in category_options:

                    options = category_options[feature]

                    preferred = {
                        "protocol_type": "tcp",
                        "service": "http",
                        "flag": "SF"
                    }

                    default_index = (
                        options.index(preferred[feature])
                        if preferred[feature] in options
                        else 0
                    )

                    record[feature] = st.selectbox(
                        feature,
                        options,
                        index=default_index
                    )

                else:

                    record[feature] = st.number_input(
                        feature,
                        value=0.0,
                        format="%.4f"
                    )

        submitted = st.form_submit_button(
            "Detect Threat",
            type="primary"
        )

    if submitted:

        input_data = pd.DataFrame([record])
        result = predict_records(input_data)

        st.subheader("Detection Result")

        st.dataframe(
            result,
            width="stretch"
        )

        final_result = result.iloc[0]["Final_Prediction"]

        if final_result == "Normal":

            st.success("Normal Network Traffic")

        else:

            st.warning(
                f"Potential Threat Detected: {final_result}"
            )

# ==========================================
# BATCH DETECTION
# ==========================================

elif page == "Batch Detection":

    st.header("Batch Network Traffic Detection")

    st.write(
        "Upload a CSV containing the 41 NSL-KDD input features."
    )

    uploaded_file = st.file_uploader(
        "Upload Network Traffic CSV",
        type=["csv"],
        key="batch_upload"
    )

    if uploaded_file:

        try:

            input_df = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")
            st.write("Total records:", len(input_df))

            missing_features = [
                f for f in BINARY_FEATURES
                if f not in input_df.columns
            ]

            if missing_features:

                st.error(
                    "Missing required features: "
                    + ", ".join(missing_features)
                )

            elif input_df.empty:

                st.warning("Uploaded CSV contains no records.")

            else:

                if st.button(
                    "🚀 Start Threat Detection",
                    width="stretch"
                ):

                    with st.spinner("Analyzing network traffic..."):

                        results = predict_records(
                            input_df[BINARY_FEATURES]
                        )

                    output = pd.concat(
                        [
                            input_df.reset_index(drop=True),
                            results.reset_index(drop=True)
                        ],
                        axis=1
                    )

                    st.session_state["last_results"] = output

                    st.success("Threat detection completed!")

                if "last_results" in st.session_state:

                    output = st.session_state["last_results"]

                    st.subheader("Detection Summary")

                    counts = output["Final_Prediction"].value_counts()

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Records",
                        len(output)
                    )

                    col2.metric(
                        "Normal Records",
                        int(
                            (output["Final_Prediction"] == "Normal").sum()
                        )
                    )

                    col3.metric(
                        "Potential Threats",
                        int(
                            (output["Final_Prediction"] != "Normal").sum()
                        )
                    )

                    fig = px.pie(
                        names=counts.index,
                        values=counts.values,
                        title="Traffic Classification Distribution"
                    )

                    st.plotly_chart(
                        fig,
                        width="stretch"
                    )

                    st.subheader("Prediction Results")

                    st.dataframe(
                        output.head(100),
                        width="stretch"
                    )

                    csv = output.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "⬇️ Download Prediction Report",
                        data=csv,
                        file_name="cyber_threat_detection_results.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error(f"CSV processing error: {e}")

# ==========================================
# EDA & ANALYSIS
# ==========================================

elif page == "EDA & Analysis":

    st.header("Exploratory Data Analysis")

    st.write(
        "Analysis of the NSL-KDD training dataset."
    )

    @st.cache_data
    def load_eda_data():

        return pd.read_csv(
            "data/nsl-kdd/KDDTrain_multiclass.csv"
        )

    df = load_eda_data()

    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Total Features", len(df.columns) - 2)
    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )
    col4.metric(
        "Attack Categories",
        df["attack_category"].nunique()
    )

    st.divider()

    # Attack category distribution

    st.subheader("Attack Category Distribution")

    attack_counts = (
        df["attack_category"]
        .value_counts()
        .reset_index()
    )

    attack_counts.columns = ["Category", "Records"]

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            attack_counts,
            x="Category",
            y="Records",
            color="Category",
            title="Records by Attack Category",
            text="Records"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with col2:

        fig = px.pie(
            attack_counts,
            names="Category",
            values="Records",
            title="Attack Category Percentage",
            hole=0.35
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.divider()

    # Protocol distribution

    st.subheader("Network Protocol Analysis")

    protocol_counts = (
        df["protocol_type"]
        .value_counts()
        .reset_index()
    )

    protocol_counts.columns = ["Protocol", "Records"]

    fig = px.bar(
        protocol_counts,
        x="Protocol",
        y="Records",
        color="Protocol",
        title="TCP, UDP and ICMP Distribution",
        text="Records"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.divider()

    # Top attack types

    st.subheader("Top 10 Attack Types")

    top_attacks = (
        df[df["attack_name"] != "normal"]["attack_name"]
        .value_counts()
        .head(10)
        .reset_index()
    )

    top_attacks.columns = ["Attack Type", "Records"]

    fig = px.bar(
        top_attacks,
        x="Records",
        y="Attack Type",
        orientation="h",
        title="Most Frequent Attack Types"
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"}
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.divider()

    # Class imbalance

    st.subheader("Class Imbalance Analysis")

    st.dataframe(
        attack_counts,
        width="stretch"
    )

    st.caption(
        "The NSL-KDD dataset contains significantly fewer "
        "R2L and U2R samples than Normal and DoS samples."
    )

# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.header("Model Performance Dashboard")

    st.write(
        "Evaluation using NSL-KDD official test predictions."
    )

    @st.cache_data
    def load_performance_data():

        return pd.read_csv(
            "reports/multiclass/two_stage_predictions.csv"
        )

    df_perf = load_performance_data()

    y_true = df_perf["Actual_Category"].astype(str)
    y_pred = df_perf["Final_Prediction"].astype(str)

    preferred_labels = [
        "Normal", "DoS", "Probe", "R2L", "U2R"
    ]

    all_labels = set(y_true.unique()) | set(y_pred.unique())

    labels = (
        [x for x in preferred_labels if x in all_labels]
        + sorted(all_labels - set(preferred_labels))
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = report["macro avg"]["f1-score"]
    weighted_f1 = report["weighted avg"]["f1-score"]

    st.caption(
        f"Evaluation Records: {len(df_perf):,}"
    )

    # Overall performance

    st.subheader("Overall Performance")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    c2.metric(
        "Macro F1-Score",
        f"{macro_f1:.4f}"
    )

    c3.metric(
        "Weighted F1-Score",
        f"{weighted_f1:.4f}"
    )

    st.divider()

    # Class-wise performance

    st.subheader("Class-wise Performance")

    class_report = pd.DataFrame(report).T.loc[
        labels,
        ["precision", "recall", "f1-score", "support"]
    ]

    class_report.index.name = "Attack Category"

    st.dataframe(
        class_report.style.format({
            "precision": "{:.3f}",
            "recall": "{:.3f}",
            "f1-score": "{:.3f}",
            "support": "{:.0f}"
        }),
        width="stretch"
    )

    # Class-wise chart

    st.subheader("Class-wise Performance Chart")

    chart_data = class_report.reset_index()

    fig = px.bar(
        chart_data,
        x="Attack Category",
        y=["precision", "recall", "f1-score"],
        barmode="group",
        title="Precision, Recall and F1-Score"
    )

    fig.update_yaxes(range=[0, 1])

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.divider()

    # Confusion matrix

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted Category",
            "y": "Actual Category",
            "color": "Records"
        },
        title="Actual vs Predicted Categories"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    st.caption(
        "Rows represent actual categories and columns represent "
        "predicted categories."
    )

    st.divider()

    # Stage 1 binary evaluation

    st.subheader("Stage 1: Binary Classification")

    actual_binary = y_true.map(
        lambda x: "normal" if x == "Normal" else "anomaly"
    )

    predicted_binary = df_perf[
        "Stage1_Prediction"
    ].astype(str)

    binary_report = classification_report(
        actual_binary,
        predicted_binary,
        labels=["normal", "anomaly"],
        output_dict=True,
        zero_division=0
    )

    b1, b2, b3 = st.columns(3)

    b1.metric(
        "Binary Accuracy",
        f"{accuracy_score(actual_binary, predicted_binary) * 100:.2f}%"
    )

    b2.metric(
        "Anomaly Precision",
        f"{binary_report['anomaly']['precision']:.3f}"
    )

    b3.metric(
        "Anomaly Recall",
        f"{binary_report['anomaly']['recall']:.3f}"
    )

    st.warning(
        "The official NSL-KDD test set contains attack types "
        "absent from training data. This particularly affects "
        "R2L and U2R detection."
    )

# ==========================================
# MODEL INFORMATION
# ==========================================

elif page == "Model Information":

    st.header("Model Information")

    st.subheader("Binary Classification Model")

    st.write("Algorithm: Extra Trees Classifier")
    st.write("Purpose: Normal vs Anomaly detection")
    st.write("Features:", len(BINARY_FEATURES))
    st.write("Threshold:", THRESHOLD)

    st.subheader("Multiclass Classification Model")

    st.write("Algorithm: Extra Trees Classifier")
    st.write("Purpose: Attack family classification")
    st.write("Features:", len(MULTICLASS_FEATURES))

    st.write(
        "Classes:",
        ", ".join(multiclass_model.classes_)
    )

    st.subheader("Known Dataset Limitations")

    st.warning("""
    The NSL-KDD official test set contains attack types that were
    absent from training data. This affects generalization,
    particularly for R2L and other less represented attacks.
    """)

    st.caption(
        "This system is an academic prototype, not a replacement "
        "for production network security monitoring."
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Combined Cyber Threat Detection System "
)
