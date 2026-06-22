
# Credit Card Fraud Detection using Imbalanced Learning Techniques

## Project Overview
Credit card fraud causes substantial financial losses for institutions and customers, posing a significant challenge for financial systems worldwide.

The inherently rare nature of fraudulent transactions leads to extremely imbalanced datasets, where fraud instances constitute a minuscule percentage of the total. This imbalance severely hampers the effectiveness of traditional machine learning models, which often achieve high accuracy but fail to adequately detect the critical minority class (fraud).

This project aims to address these challenges by developing and evaluating robust machine learning models for credit card fraud detection. We specifically investigate multiple imbalanced-learning techniques to improve the model's ability to accurately identify fraudulent transactions, prioritizing a balanced performance in terms of precision and recall.

## Dataset

**Source:** Kaggle

**Description:** The dataset contains credit card transactions, labeled as either fraudulent (Class = 1) or legitimate (Class = 0). Due to confidentiality, the original features (V1-V28) have been anonymized using Principal Component Analysis (PCA). The `Time` feature contains the seconds elapsed between each transaction and the first transaction in the dataset, and `Amount` is the transaction amount.

**Key Characteristics:**
-   **Size:** 283,726 transactions after removing duplicates.
-   **Features:** 30 numerical features (V1-V28, Time, Amount) and 1 target variable (Class).
-   **Class Imbalance:** Highly imbalanced, with approximately 99.83% legitimate transactions and only 0.17% fraudulent transactions.

## Project Workflow

1.  **Data Loading & Initial Exploration:** Loaded the dataset and performed initial checks on its structure and basic statistics.
2.  **Data Cleaning:** Identified and removed duplicate transaction records.
3.  **Class Imbalance Analysis:** Quantified and visualized the extreme imbalance between legitimate and fraudulent transactions.
4.  **Exploratory Data Analysis (EDA):** Analyzed transaction amount distribution and feature correlations, including a heatmap and individual feature correlations with the target variable.
5.  **Feature Engineering:** Applied Robust Scaling to `Time` and `Amount` features to standardize their ranges.
6.  **Train-Test Split:** Split the dataset into training and testing sets using stratified sampling to maintain the class distribution.
7.  **Model Training & Evaluation:** Trained and evaluated multiple models, including Logistic Regression, Random Forest, and XGBoost, incorporating various class imbalance handling techniques (SMOTE, Undersampling, Class Weighting, `scale_pos_weight`).
8.  **Model Comparison:** Compared models based on key metrics such as Precision, Recall, F1-Score, and ROC-AUC.
9.  **Best Model Selection:** Selected the **Random Forest (Baseline)** model as the best performer based on its F1-score.
10. **Detailed Analysis of Best Model:** Performed in-depth analysis of the best model's performance using Confusion Matrix, ROC Curve, and Precision-Recall Curve. Conducted threshold tuning and employed SHAP for model explainability.
11. **Cost-Based Evaluation:** Discussed the implications of false positives and false negatives in the context of fraud detection.

## Folder Structure

```
Fraud Detection/
├── fraud_detection_imbalanced_learning.ipynb
├── images/
│   ├── class_distribution.png
│   ├── amount_distribution.png
│   ├── correlation_heatmap.png
│   ├── feature_correlation_with_fraud_class.png
│   ├── confusion_matrix_rf_baseline.png
│   ├── roc_curve_rf_baseline.png
│   ├── precision_recall_curve_rf_baseline.png
│   └── shap_summary_rf_baseline.png
├── README.md
├── requirements.txt
└── .gitignore
```

## Exploratory Data Analysis

### Class Distribution Analysis
The target variable (`Class`) is highly imbalanced. After removing duplicate records, approximately **99.83%** of transactions are legitimate (`Class = 0`), while only **0.17%** are fraudulent (`Class = 1`). This extreme imbalance highlights the necessity of using appropriate evaluation metrics (Precision, Recall, F1-Score) and imbalance handling techniques.

### Transaction Amount Distribution
The distribution of transaction amounts is highly skewed, with most transactions concentrated at lower amounts and a small number of high-value outliers. Fraudulent transactions are barely visible in the overall distribution due to their rarity.

### Correlation Heatmap Analysis
The PCA-transformed features (V1-V28) show very weak pairwise correlations, as expected. This low multicollinearity is beneficial for many machine learning algorithms.

### Feature Correlation with Fraud Class
Features such as **V17, V14, V12, and V10** show the most significant negative correlations with the `Class` variable, while **V4 and V11** exhibit strong positive correlations. These features are most indicative of fraudulent activity.

## Visualizations

### Class Distribution
![Class Distribution](images/class_distribution.png)

### Feature Correlation with Fraud Class
![Feature Correlation with Fraud Class](images/feature_correlation_with_fraud_class.png)

### Confusion Matrix for Random Forest (Baseline)
![Confusion Matrix](images/confusion_matrix_rf_baseline.png)

### ROC Curve for Random Forest (Baseline)
![ROC Curve](images/roc_curve_rf_baseline.png)

### Precision-Recall Curve for Random Forest (Baseline)
![Precision-Recall Curve](images/precision_recall_curve_rf_baseline.png)

### SHAP Feature Importance for Random Forest (Baseline)
![SHAP Summary Plot](images/shap_summary_rf_baseline.png)

## Models Evaluated

We evaluated the following models and techniques:
-   **Logistic Regression:** Baseline, with SMOTE, with Undersampling, with Class Weighting.
-   **Random Forest:** Baseline, with Class Weighting (Balanced).
-   **XGBoost:** Baseline, with `scale_pos_weight`.

## Model Comparison

The table below summarizes the performance of all evaluated models, sorted by F1-Score:

| Model                               | Precision | Recall  | F1      | ROC-AUC |
|:------------------------------------|:----------|:--------|:--------|:--------|
| Random Forest (Baseline)            | 0.97      | 0.74    | 0.84    | 0.93    |
| Random Forest (Balanced)            | 0.99      | 0.72    | 0.83    | 0.93    |
| XGBoost (Baseline)                  | 0.93      | 0.73    | 0.82    | 0.97    |
| XGBoost (Balanced)                  | 0.76      | 0.79    | 0.77    | 0.97    |
| Logistic Regression (Baseline)      | 0.85      | 0.58    | 0.69    | 0.96    |
| Logistic Regression (Class Weighting) | 0.06      | 0.87    | 0.11    | 0.97    |
| Logistic Regression (SMOTE)         | 0.05      | 0.87    | 0.10    | 0.96    |
| Logistic Regression (Undersampling) | 0.05      | 0.87    | 0.10    | 0.96    |


## Best Model

The **Random Forest (Baseline)** model was identified as the best performer for credit card fraud detection, based on its F1-score (0.838), which balances precision and recall effectively.

## Threshold Tuning

Adjusting the classification threshold allows for optimization based on business priorities:

| Threshold | Precision | Recall | F1-Score |
|:----------|:----------|:-------|:---------|
| 0.5       | 0.97      | 0.74   | 0.84     |
| 0.4       | 0.95      | 0.75   | 0.84     |
| 0.3       | 0.88      | 0.76   | 0.81     |
| 0.7       | 0.98      | 0.65   | 0.78     |

-   **0.5 (Default):** Highest F1-Score, good balance.
-   **0.4:** Slightly higher recall, minimal F1-score drop, potentially suitable if missing fraud is slightly more costly.
-   **0.7:** Highest precision, lowest recall, suitable if minimizing false positives is paramount.

## Results and Key Findings

### Model Performance
The Random Forest (Baseline) model exhibited robust performance:
*   **Confusion Matrix**: Achieved 56649 True Negatives (correctly identified legitimate transactions) and only 2 False Positives (legitimate transactions incorrectly flagged as fraud). It successfully identified 70 True Positives (actual fraud cases) while missing 25 (False Negatives).
    *   **Insight**: The exceptionally low false positive rate (only 2 FPs) is highly desirable, minimizing unnecessary investigations and customer inconvenience.
*   **ROC Curve**: Demonstrated an excellent ROC-AUC score of **0.93**, indicating strong discriminative power in distinguishing between fraudulent and legitimate transactions.
*   **Precision-Recall Curve**: Showed high precision maintained even as recall increased, which is particularly informative for imbalanced datasets like this one, confirming the model's ability to identify fraud effectively with a low rate of false alarms.

### Threshold Tuning
Analysis of different classification thresholds revealed important trade-offs:
*   **Default Threshold (0.5)**: Achieved the highest F1-Score (0.838), balancing Precision (0.972) and Recall (0.737).
*   **Lower Thresholds (e.g., 0.4)**: Increased Recall (0.747) slightly, detecting more fraud, but with a minor drop in Precision (0.947). This might be suitable if the cost of missing fraud is slightly higher than the cost of false alarms.
*   **Higher Thresholds (e.g., 0.7)**: Maximized Precision (0.984), leading to fewer false alarms, but at the expense of lower Recall (0.653), meaning more missed fraud cases.

### SHAP Explainability
SHAP (SHapley Additive exPlanations) provided crucial insights into feature importance and individual predictions:
*   **Feature Importance**: Features like **V14, V10, V12, V17**, and others were identified as the most influential in the model's predictions, indicating their strong contribution to classifying transactions as fraudulent or legitimate.
*   **Individual Predictions (Force Plot)**: SHAP force plots for individual transactions revealed how specific feature values (e.g., a particular value for V14) pushed the model's prediction towards or away from fraud, enhancing model transparency and allowing for case-by-case analysis.

## Technologies Used

*   Python
*   pandas
*   numpy
*   matplotlib
*   seaborn
*   scikit-learn
*   imbalanced-learn (imblearn)
*   SHAP (shap)
*   XGBoost (xgboost)
*   Kagglehub

## Author
Desire
