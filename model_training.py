import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data():
    """Load and preprocess the dataset"""
    try:
        # Load the dataset
        df = pd.read_csv('data/LIMFADD.csv')
        print(f"Dataset loaded successfully with {len(df)} rows and {len(df.columns)} columns")
        print("Columns:", df.columns.tolist())
        
        # Display basic info
        print("\nDataset Info:")
        print(df.info())
        print("\nFirst few rows:")
        print(df.head())
        
        return df
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

def train_model():
    """Train the fake account detection model"""
    df = load_and_preprocess_data()
    if df is None:
        print("Failed to load dataset. Please check the file path.")
        return
    
    # Assuming the dataset has a target column - adjust based on your actual data
    # Common target column names might be: 'fake', 'is_fake', 'label', 'class'
    target_column = None
    possible_targets = ['fake', 'is_fake', 'label', 'class', 'target']
    
    for col in possible_targets:
        if col in df.columns:
            target_column = col
            break
    
    if target_column is None:
        print("Could not find target column. Available columns:", df.columns.tolist())
        return
    
    print(f"Using target column: {target_column}")
    
    # Prepare features and target
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # Handle missing values
    X = X.fillna(0)
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Train Random Forest model
    print("\nTraining Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight='balanced'
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate the model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save the model
    joblib.dump(model, 'fake_account_model.pkl')
    print("\nModel saved as 'fake_account_model.pkl'")
    
    # Print feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 10 Most Important Features:")
    print(feature_importance.head(10))
    
    return model, X.columns.tolist()

if __name__ == '__main__':
    train_model()