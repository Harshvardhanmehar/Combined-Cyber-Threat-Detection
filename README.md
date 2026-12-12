# Combined Cyber Threat Detection System

## 1. Project Introduction

The **Combined Cyber Threat Detection System** is an AI-based network intrusion detection application developed using Machine Learning.

The system analyzes network traffic and identifies whether the traffic is normal or potentially malicious. It uses a two-stage machine learning architecture to detect network anomalies and classify different attack categories.

The project uses the NSL-KDD dataset and Extra Trees Classifier algorithms to identify network attacks.

The application provides an interactive Streamlit dashboard for single-record prediction, batch detection, exploratory data analysis and model performance evaluation.

---

## 2. Problem Statement

Cyber attacks are increasing and traditional security systems may not identify all suspicious network activities.

Manual monitoring of network traffic is time-consuming and difficult when large amounts of data are generated.

Therefore, an intelligent system is required that can automatically analyze network traffic, identify suspicious activities and classify potential cyber threats using Machine Learning.

---

## 3. Project Objectives  

- Develop an AI-based network intrusion detection system.
- Identify normal and anomalous network traffic.
- Classify detected attacks into different categories.
- Apply a two-stage machine learning architecture.
- Analyze network traffic using the NSL-KDD dataset.
- Provide single and batch prediction facilities.
- Display model performance through an interactive dashboard.
- Generate downloadable prediction reports.

---

## 4. Dataset Description

This project uses the **NSL-KDD dataset**, which is widely used for network intrusion detection research.

The dataset contains network connection records with 41 input features.

Some important features include:

- Duration
- Protocol Type
- Service
- Flag
- Source Bytes
- Destination Bytes
- Count
- Same Service Rate
- Destination Host Count

### Attack Categories

| Category | Description |
|---|---|
| Normal | Legitimate network traffic |
| DoS | Denial of Service |
| Probe | Network scanning and information gathering |
| R2L | Remote to Local attack |
| U2R | User to Root attack |

Training dataset: 125,973 records.

Official test dataset: 22,544 records.

---

## 5. Proposed System Architecture

The project uses a two-stage classification approach.

### Stage 1: Binary Classification

The first Extra Trees Classifier identifies network traffic as:

- Normal
- Anomaly

A probability threshold of 0.40 is used for anomaly detection.

### Stage 2: Multiclass Classification

If Stage 1 identifies traffic as anomalous, the second Extra Trees Classifier attempts to identify the attack category.

Possible categories:

- DoS
- Probe
- R2L
- U2R
- Normal

If the second stage predicts Normal for traffic already identified as anomalous, the system reports it as Anomaly - Family Uncertain.

### Workflow

1. Input network traffic.
2. Extract the 41 required features.
3. Perform binary classification.
4. If normal, return Normal.
5. If anomalous, perform multiclass classification.
6. Display the final prediction and confidence information.

---

## 6. Algorithms and Technologies Used

### Machine Learning Algorithm

**Extra Trees Classifier**

Extra Trees (Extremely Randomized Trees) is an ensemble learning algorithm that combines multiple decision trees to make predictions.

It is used in both stages of the proposed detection architecture.

### Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Extra Trees | Classification |
| Joblib | Model loading and saving |
| Streamlit | Interactive dashboard |
| Plotly | Interactive charts |
| Matplotlib | Data visualization |

---

## 7. Dashboard Features

The application contains six main sections.

### 1. Overview
Displays the project introduction, detection architecture and recorded evaluation metrics.

### 2. Single Prediction
Allows users to enter network traffic features and predict whether the traffic is normal or suspicious.

### 3. Batch Detection
Allows users to upload a CSV file containing network traffic records and analyze multiple records together.

Users can also download the prediction results.

### 4. EDA & Analysis
Displays dataset statistics and visualizations, including:

- Attack category distribution
- Protocol distribution
- Top attack types
- Class imbalance analysis

### 5. Model Performance
Displays evaluation results using the saved official test predictions.

It includes:

- Accuracy
- Macro F1-score
- Weighted F1-score
- Precision
- Recall
- Class-wise F1-score
- Confusion matrix
- Stage 1 binary classification metrics

### 6. Model Information
Displays model details, algorithms, classification features and dataset limitations.

---

## 8. Model Evaluation Results

The following results were recorded during evaluation on the NSL-KDD official test dataset.

| Metric | Result |
|---|---:|
| Stage 1 Binary Accuracy | 80.70% |
| End-to-End Accuracy | 76.02% |
| Evaluation Records | 22,544 |
| Input Features | 41 |
| Stage 1 Threshold | 0.40 |

### Class-wise Performance

| Attack Category | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Normal | 0.70 | 0.96 | 0.81 |
| DoS | 0.96 | 0.81 | 0.88 |
| Probe | 0.84 | 0.66 | 0.74 |
| R2L | 0.98 | 0.06 | 0.11 |
| U2R | 0.64 | 0.13 | 0.22 |

These values represent the recorded two-stage evaluation results.

**Note:** The official test dataset contains attack types that were not present in the training dataset. This affects generalization, particularly for less-represented attack categories such as R2L and U2R. The test dataset was also used during earlier experiments, so these results should be considered exploratory rather than a pristine independent benchmark.

---

## 9. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/mahasweta99/cybersecurity-threat-ai.git
cd cybersecurity-threat-ai
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate the Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

---

## 10. Project Structure

```text
cybersecurity-threat-ai/
│
├── app.py
│
├── data/
│   └── nsl-kdd/
│       ├── KDDTrain_multiclass.csv
│       ├── KDDTest_multiclass.csv
│       └── Other dataset files
│
├── models/
│   ├── extra_trees_threshold_candidate.pkl
│   └── multiclass/
│       └── extra_trees_multiclass.pkl
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── predict.py
│   ├── two_stage_predict.py
│   └── Other experiment scripts
│
├── reports/
│   └── multiclass/
│       └── two_stage_predictions.csv
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

---

## 11. Limitations

- The system is trained and evaluated using the NSL-KDD dataset.
- Some attack categories have very few training records.
- Certain attack types in the official test dataset are absent from training data.
- Detection performance may vary on real-world network traffic.
- The application is an academic prototype and is not a replacement for production security infrastructure.

---

## 12. Future Scope

- Integrate real-time network packet monitoring.
- Add additional datasets for improved generalization.
- Improve detection of rare attack categories.
- Explore Deep Learning-based intrusion detection.
- Develop alert notifications for suspicious traffic.
- Improve deployment and scalability.

---

## 13. Conclusion

The Combined Cyber Threat Detection System demonstrates how Machine Learning can be applied to network intrusion detection.

The proposed two-stage Extra Trees architecture first identifies anomalous network traffic and then attempts to classify the detected attacks into specific categories.

The Streamlit dashboard makes the system easier to use by providing single prediction, batch detection, data analysis and model performance visualization.

This project provides a practical academic implementation of machine learning techniques for cybersecurity.

---

## Author

**MCA Advanced Project**

**Project Title:** Combined Cyber Threat Detection System

**Technologies:** Python, Machine Learning, Scikit-learn and Streamlit
