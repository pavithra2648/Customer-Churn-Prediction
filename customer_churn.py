import pandas as pd

# Load the customer dataset
data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Display the first 5 rows
print(data.head())
# Check the number of rows and columns
print("Dataset Shape:", data.shape)

# Display all column names
print("Column Names:")
print(data.columns)

# Get information about the dataset
print("Dataset Information:")
data.info()
# Check missing values
print("Missing Values:")
print(data.isnull().sum())

# Check duplicate records
print("Duplicate Records:")
print(data.duplicated().sum())
# Convert TotalCharges into numeric values
data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"], errors="coerce"
)

# Check missing values again
print("Missing values after conversion:")
print(data.isnull().sum())

# Check total missing values
print("Total missing values:", data.isnull().sum().sum())
# Display rows with missing TotalCharges
missing_data = data[data["TotalCharges"].isnull()]

print("Rows with missing TotalCharges:")
print(missing_data[["customerID", "tenure", "TotalCharges"]])
# Replace missing TotalCharges with 0
data["TotalCharges"] = data["TotalCharges"].fillna(0)

# Check missing values again
print("Missing values after cleaning:")
print(data.isnull().sum().sum())

# Check dataset shape
print("Final Dataset Shape:", data.shape)
# Find categorical columns
categorical_columns = data.select_dtypes(include="str").columns

print("Categorical Columns:")
print(categorical_columns)
print("Number of categorical columns:", len(categorical_columns))

for column in categorical_columns:
    print(column, ":", data[column].unique())
    # Display unique values in categorical columns
for column in categorical_columns:
    print("\n", column)
    print(data[column].unique())
    # Remove customerID because it is only an identifier
data = data.drop("customerID", axis=1)

# Separate input features and target
X = data.drop("Churn", axis=1)
y = data["Churn"]

print("Input Features Shape:", X.shape)
print("Target Shape:", y.shape)
# Convert categorical columns into numerical values
X = pd.get_dummies(X, drop_first=True, dtype=int)

# Display the encoded data
print("Encoded Dataset:")
print(X.head())

# Check the new dataset shape
print("Encoded Shape:", X.shape)
# Convert target values into numbers
y = y.map({"No": 0, "Yes": 1})

print("Encoded Target Values:")
print(y.head())

print("Target Data Type:", y.dtype)
# TASK 5: EXPLORATORY DATA ANALYSIS (EDA)

# 1. Check customer churn distribution
print("\nCustomer Churn Distribution:")
print(data["Churn"].value_counts())
# 2. Calculate customer churn percentage
print("\nChurn Percentage:")
print(data["Churn"].value_counts(normalize=True) * 100)
# 3. Visualize customer churn distribution

import matplotlib.pyplot as plt
import seaborn as sns

sns.countplot(x="Churn", data=data)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.savefig("churn_distribution.png", dpi=300, bbox_inches="tight")
# 4. Analyse churn based on contract type

sns.countplot(x="Contract", hue="Churn", data=data)

plt.title("Customer Churn Based on Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.savefig("contract_churn.png", dpi=300, bbox_inches="tight")
plt.close()
# 5. Calculate churn percentage based on contract type

contract_churn = pd.crosstab(
    data["Contract"],
    data["Churn"],
    normalize="index"
) * 100

print("\nChurn Percentage by Contract Type:")
print(contract_churn)
# 6. Analyse customer churn based on tenure

sns.boxplot(x="Churn", y="tenure", data=data)

plt.title("Customer Churn Based on Tenure")
plt.xlabel("Churn Status")
plt.ylabel("Tenure (Months)")

plt.savefig("tenure_churn.png", dpi=300, bbox_inches="tight")
# 7. Analyse customer churn based on monthly charges

sns.boxplot(x="Churn", y="MonthlyCharges", data=data)

plt.title("Customer Churn Based on Monthly Charges")
plt.xlabel("Churn Status")
plt.ylabel("Monthly Charges")

plt.savefig("monthly_charges.png", dpi=300, bbox_inches="tight")
# 8. Analyse customer churn based on internet service

sns.countplot(x="InternetService", hue="Churn", data=data)

plt.title("Customer Churn Based on Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Number of Customers")

plt.savefig("internet_service.png", dpi=300, bbox_inches="tight")
# 9. Analyse customer churn based on payment method

sns.countplot(x="PaymentMethod", hue="Churn", data=data)

plt.title("Customer Churn Based on Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Number of Customers")
plt.xticks(rotation=30)

plt.savefig("payment_method.png", dpi=300, bbox_inches="tight")
# 10. Analyse churn based on monthly charges

sns.histplot(
    data=data,
    x="MonthlyCharges",
    hue="Churn",
    bins=30,
    kde=True
)

plt.title("Monthly Charges Distribution by Churn")
plt.xlabel("Monthly Charges")
plt.ylabel("Number of Customers")

plt.savefig("monthly_distribution.png", dpi=300, bbox_inches="tight")
# 11. Analyse customer churn based on Internet Service

sns.countplot(x="InternetService", hue="Churn", data=data)

plt.title("Customer Churn Based on Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Number of Customers")

plt.savefig("internet_service_2.png", dpi=300, bbox_inches="tight")
# 12. Analyse customer churn based on Payment Method

sns.countplot(x="PaymentMethod", hue="Churn", data=data)

plt.title("Customer Churn Based on Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Number of Customers")
plt.xticks(rotation=30)

plt.savefig("payment_method_2.png", dpi=300, bbox_inches="tight")
# 13. Average Monthly Charges Based on Churn

average_charges = data.groupby("Churn")["MonthlyCharges"].mean()

print("\nAverage Monthly Charges Based on Churn:")
print(average_charges)
# Task 6: Identify Important Features

# Select numerical columns
numerical_data = data.select_dtypes(include=["int64", "float64"])

# Calculate correlation
correlation = numerical_data.corr()

print("\nCorrelation Matrix:")
print(correlation)
# Visualize Correlation Using Heatmap

plt.figure(figsize=(10, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png", dpi=300, bbox_inches="tight")
# Task 6: Prepare Data for Feature Importance

from sklearn.ensemble import RandomForestClassifier

# Create a Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model
rf_model.fit(X, y)

print("\nRandom Forest model trained successfully!")
# Task 6: Identify Important Features

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X, y)

print("\nRandom Forest model trained successfully!")

# Feature Importance
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")
print(feature_importance.head(10))
# Feature Importance Graph

plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important Features")
plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.savefig("feature_importance.png", dpi=300, bbox_inches="tight")
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
# -------- TASK 7: MODEL EVALUATION --------

# Step 1: Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)
# Step 3: Train Random Forest Model

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

print("\nModel trained using training data successfully!")
# Step 4: Make Predictions

y_pred = rf_model.predict(X_test)

print("\nPredictions completed successfully!")

print("\nFirst 10 Actual Values:")
print(y_test.head(10).values)

print("\nFirst 10 Predicted Values:")
print(y_pred[:10])
# Step 5: Calculate Model Accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")
# Step 6: Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Confusion Matrix Graph

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Churn", "Churn"],
    yticklabels=["No Churn", "Churn"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")
# Step 7: Classification Report

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
# Task 8: Improve Model Performance

rf_balanced = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

rf_balanced.fit(X_train, y_train)

y_pred_balanced = rf_balanced.predict(X_test)

print("\nBalanced Model Accuracy:")
print(accuracy_score(y_test, y_pred_balanced) * 100, "%")

print("\nBalanced Classification Report:")
print(classification_report(y_test, y_pred_balanced))
import joblib
# Task 9: Save the Model

joblib.dump(rf_balanced, "customer_churn_model.pkl")

print("\nModel saved successfully!")
# Task 10: Load the Saved Model

loaded_model = joblib.load("customer_churn_model.pkl")

print("\nSaved model loaded successfully!")

# Test prediction
sample_prediction = loaded_model.predict(X_test.iloc[:5])

print("\nSample Predictions:")
print(sample_prediction)
# Task 11: Display Customer Churn Predictions

sample_predictions = loaded_model.predict(X_test.iloc[:10])

for i, prediction in enumerate(sample_predictions):
    if prediction == 1:
        print(f"Customer {i+1}: Likely to Churn")
    else:
        print(f"Customer {i+1}: Likely to Stay")
        # Task 12: Prediction Probabilities

probabilities = loaded_model.predict_proba(X_test.iloc[:10])

print("\nCustomer Churn Probabilities:")

for i, probability in enumerate(probabilities):
    print(f"\nCustomer {i+1}:")
    print(f"Stay Probability: {probability[0] * 100:.2f}%")
    print(f"Churn Probability: {probability[1] * 100:.2f}%")
    # Task 13: Visualize Predictions

prediction_results = pd.Series(y_pred_balanced).map({
    0: "Stay",
    1: "Churn"
})

plt.figure(figsize=(7, 5))

sns.countplot(
    x=prediction_results,
    hue=prediction_results,
    palette="Set2",
    legend=False
)

plt.title("Predicted Customer Churn Distribution")
plt.xlabel("Customer Status")
plt.ylabel("Number of Customers")

plt.savefig("predicted_churn.png", dpi=300, bbox_inches="tight")
# Task 13: Visualize Predictions

prediction_results = pd.Series(y_pred_balanced).map({
    0: "Stay",
    1: "Churn"
})

plt.figure(figsize=(7, 5))

sns.countplot(
    x=prediction_results,
    hue=prediction_results,
    palette="Set2",
    legend=False
)

plt.title("Predicted Customer Churn Distribution")
plt.xlabel("Customer Status")
plt.ylabel("Number of Customers")

plt.savefig("predicted_churn_2.png", dpi=300, bbox_inches="tight")
# Task 14: Save Model Performance Results

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

results = {
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Score": [
        accuracy_score(y_test, y_pred_balanced),
        precision_score(y_test, y_pred_balanced),
        recall_score(y_test, y_pred_balanced),
        f1_score(y_test, y_pred_balanced)
    ]
}

results_df = pd.DataFrame(results)

results_df.to_csv("model_performance.csv", index=False)

print("\nModel Performance Results:")
print(results_df)

print("\nPerformance results saved successfully!")
# Task 15: Final Project Summary

print("\n========== CUSTOMER CHURN PREDICTION PROJECT ==========")

print("\nProject: Customer Churn Prediction")
print("Algorithm: Random Forest Classifier")
print("Dataset: IBM Telco Customer Churn")

print("\nDataset Details:")
print("Total Customers:", len(data))
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))
print("Total Features:", X.shape[1])

print("\nModel Performance:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_balanced) * 100:.2f}%")
print(f"Precision: {precision_score(y_test, y_pred_balanced) * 100:.2f}%")
print(f"Recall: {recall_score(y_test, y_pred_balanced) * 100:.2f}%")
print(f"F1 Score: {f1_score(y_test, y_pred_balanced) * 100:.2f}%")

print("\nModel File: customer_churn_model.pkl")
print("Results File: model_performance.csv")

print("\n========== PROJECT COMPLETED ==========")