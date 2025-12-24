import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class LoanPredictionModel:
    def __init__(self):
        self.model = LogisticRegression(random_state=42)
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        
    def load_and_explore_data(self, file_path):
        """Load and explore the dataset"""
        print("Loading dataset...")
        self.df = pd.read_csv(file_path)
        
        print(f"Dataset shape: {self.df.shape}")
        print("\nFirst 5 rows:")
        print(self.df.head())
        
        print("\nDataset info:")
        print(self.df.info())
        
        print("\nMissing values:")
        print(self.df.isnull().sum())
        
        print("\nTarget variable distribution:")
        print(self.df['loan_status'].value_counts())
        
        return self.df
    
    def clean_and_preprocess_data(self):
        """Clean and preprocess the data"""
        print("\nCleaning and preprocessing data...")
        
        # Create a copy for processing
        df_processed = self.df.copy()
        
        # Handle missing values if any
        df_processed = df_processed.dropna()
        
        # Separate features and target
        X = df_processed.drop(['loan_status'], axis=1)
        y = df_processed['loan_status']
        
        # Encode categorical variables
        categorical_columns = ['Brand', 'Model', 'Fuel_Type', 'Transmission', 'Owner_Type']
        
        for col in categorical_columns:
            if col in X.columns:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col])
                self.label_encoders[col] = le
                print(f"Encoded {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")
        
        # Encode target variable
        target_encoder = LabelEncoder()
        y_encoded = target_encoder.fit_transform(y)
        self.target_encoder = target_encoder
        print(f"Target encoding: {dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_)))}")
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Scale numerical features
        X_scaled = self.scaler.fit_transform(X)
        
        return X_scaled, y_encoded
    
    def train_model(self, X, y):
        """Train the logistic regression model"""
        print("\nSplitting data into train and test sets...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set size: {X_train.shape[0]}")
        print(f"Test set size: {X_test.shape[0]}")
        
        print("\nTraining logistic regression model...")
        self.model.fit(X_train, y_train)
        
        # Store test data for evaluation
        self.X_test = X_test
        self.y_test = y_test
        
        return X_train, X_test, y_train, y_test
    
    def evaluate_model(self):
        """Evaluate the model performance"""
        print("\nEvaluating model performance...")
        
        # Make predictions
        y_pred = self.model.predict(self.X_test)
        y_pred_proba = self.model.predict_proba(self.X_test)
        
        # Calculate accuracy
        accuracy = accuracy_score(self.y_test, y_pred)
        print(f"Accuracy: {accuracy:.3f}")
        
        # Classification report
        print("\nClassification Report:")
        target_names = self.target_encoder.classes_
        print(classification_report(self.y_test, y_pred, target_names=target_names))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        print("\nConfusion Matrix:")
        print(cm)
        
        return accuracy, y_pred, y_pred_proba
    
    def plot_results(self, y_pred):
        """Plot confusion matrix and feature importance"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.target_encoder.classes_,
                   yticklabels=self.target_encoder.classes_, ax=axes[0])
        axes[0].set_title('Confusion Matrix')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        
        # Feature Importance (coefficients)
        feature_importance = abs(self.model.coef_[0])
        feature_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': feature_importance
        }).sort_values('importance', ascending=True)
        
        axes[1].barh(feature_df['feature'], feature_df['importance'])
        axes[1].set_title('Feature Importance (Absolute Coefficients)')
        axes[1].set_xlabel('Importance')
        
        plt.tight_layout()
        plt.show()
    
    def predict_new_loan(self, loan_data):
        """Predict loan status for new data"""
        # Convert input to DataFrame
        if isinstance(loan_data, dict):
            loan_df = pd.DataFrame([loan_data])
        else:
            loan_df = pd.DataFrame(loan_data)
        
        # Encode categorical variables
        for col in ['education', 'gender']:
            if col in loan_df.columns and col in self.label_encoders:
                loan_df[col] = self.label_encoders[col].transform(loan_df[col])
        
        # Ensure columns are in the same order as training data
        loan_df = loan_df[self.feature_names]
        
        # Scale the features
        loan_scaled = self.scaler.transform(loan_df)
        
        # Make prediction
        prediction = self.model.predict(loan_scaled)
        probability = self.model.predict_proba(loan_scaled)
        
        # Decode prediction
        predicted_status = self.target_encoder.inverse_transform(prediction)
        
        return predicted_status[0], probability[0]

def main():
    # Initialize the model
    loan_model = LoanPredictionModel()
    
    # Load and explore data
    df = loan_model.load_and_explore_data('loan_data_program.csv')
    
    # Clean and preprocess data
    X, y = loan_model.clean_and_preprocess_data()
    
    # Train the model
    X_train, X_test, y_train, y_test = loan_model.train_model(X, y)
    
    # Evaluate the model
    accuracy, y_pred, y_pred_proba = loan_model.evaluate_model()
    
    # Plot results
    loan_model.plot_results(y_pred)
    
    # Example prediction on new data
    print("\n" + "="*50)
    print("EXAMPLE PREDICTION ON NEW DATA")
    print("="*50)
    
    new_loan = {
        'Brand': 'Hyundai',
        'Model': 'Creta',
        'Year': 2020,
        'KM_Driven': 15000,
        'Fuel_Type': 'Petrol',
        'Transmission': 'Automatic',
        'Owner_Type': 'First Owner',
        'Mileage_kmpl': 17.5,
        'Engine_cc': 1500
    }
    
    predicted_status, probability = loan_model.predict_new_loan(new_loan)
    
    print(f"Loan Details: {new_loan}")
    print(f"Predicted Status: {predicted_status}")
    print(f"Probability - Collection: {probability[0]:.3f}, Paid Off: {probability[1]:.3f}")
    
    # Interactive prediction function
    def interactive_prediction():
        print("\n" + "="*50)
        print("INTERACTIVE LOAN PREDICTION")
        print("="*50)
        
        try:
            loan_amount = float(input("Enter loan amount: $"))
            loan_term = int(input("Enter loan term (months): "))
            age = int(input("Enter age: "))
            education = input("Enter education (High School/Bachelor/Master/PhD): ")
            gender = input("Enter gender (Male/Female): ")
            employment_years = int(input("Enter employment years: "))
            annual_income = float(input("Enter annual income: $"))
            credit_score = int(input("Enter credit score: "))
            debt_to_income = float(input("Enter debt-to-income ratio (0.0-1.0): "))
            
            new_loan = {
                'loan_amount': loan_amount,
                'loan_term': loan_term,
                'age': age,
                'education': education,
                'gender': gender,
                'employment_years': employment_years,
                'annual_income': annual_income,
                'credit_score': credit_score,
                'debt_to_income': debt_to_income
            }
            
            predicted_status, probability = loan_model.predict_new_loan(new_loan)
            
            print(f"\nPredicted Status: {predicted_status}")
            print(f"Confidence: {max(probability):.1%}")
            print(f"Probability - Collection: {probability[0]:.1%}")
            print(f"Probability - Paid Off: {probability[1]:.1%}")
            
        except Exception as e:
            print(f"Error in prediction: {e}")
    
    # Uncomment the line below to enable interactive prediction
    # interactive_prediction()

if __name__ == "__main__":
    main()
