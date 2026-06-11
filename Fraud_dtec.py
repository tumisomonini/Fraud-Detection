# Import required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import pickle

# 1. Load and preprocess data
def load_and_preprocess_data(filepath):
    df = pd.read_csv(filepath)

    # Handle missing values
    df.fillna(df.mean(numeric_only=True), inplace=True)
    df.fillna('Unknown', inplace=True)

    # Encode categorical variables (only if 'category' column exists)
    if 'category' in df.columns:
        df = pd.get_dummies(df, columns=['category'])

    # Normalize numerical features (only if 'time' column exists)
    scaler = StandardScaler()
    numeric_cols = ['amount']
    if 'time' in df.columns:
        numeric_cols.append('time')
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    return df

# 2. Train a fraud detection model
def train_model(X_train, y_train, model_type='random_forest'):
    if model_type == 'random_forest':
        model = RandomForestClassifier(random_state=42)
    elif model_type == 'logistic_regression':
        model = LogisticRegression(max_iter=1000, random_state=42)
    else:
        raise ValueError("Invalid model_type. Choose 'random_forest' or 'logistic_regression'.")

    model.fit(X_train, y_train)
    return model

# 3. Evaluate the model
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

# 4. Detect fraudulent transactions
def detect_fraud(model, df, feature_columns):
    X = df[feature_columns]
    df['predicted_fraud'] = model.predict(X)
    fraudulent_transactions = df[df['predicted_fraud'] == 1]
    return fraudulent_transactions

# 5. Save the model
def save_model(model, filepath):
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)

# Main execution
if __name__ == "__main__":
    # Load and preprocess data
    df = load_and_preprocess_data('transactions.csv')

    # Split into features and labels
    X = df.drop(columns=['is_fraud', 'transaction_id'])
    y = df['is_fraud']

    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train the model (choose 'random_forest' or 'logistic_regression')
    model = train_model(X_train, y_train, model_type='random_forest')

    # Evaluate the model
    evaluate_model(model, X_test, y_test)

    # Detect fraudulent transactions
    feature_columns = X.columns
    fraudulent_transactions = detect_fraud(model, df, feature_columns)
    print("\nFlagged Fraudulent Transactions:")
    print(fraudulent_transactions[['transaction_id', 'amount', 'predicted_fraud']])

    # Save the model
    save_model(model, 'fraud_detection_model.pkl')
