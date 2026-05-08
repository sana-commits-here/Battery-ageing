import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib
import os

def train_final_intelligent_model():
    """
    Loads the master dataset with intelligent features and trains the final,
    most accurate model for the project.
    """
    print("Starting final model training on the intelligent feature dataset...")
    
    master_file_path = os.path.join('data', 'master_dataset.csv')

    if not os.path.isfile(master_file_path):
        print("FATAL ERROR: Master dataset not found. Please run 'create_dataset.py' first.")
        return

    try:
        final_df = pd.read_csv(master_file_path)
        final_df.dropna(inplace=True)
        print(f"Successfully processed {len(final_df)} total cycle records.")
    except Exception as e:
        print(f"CRITICAL ERROR: Could not process the master dataset. Error: {e}")
        return

    # --- Model Training with Intelligent Features ---
    # These features match the ones created in create_dataset.py
    features = ['cycle_number', 'start_voltage', 'end_voltage', 'avg_temp']
    target = 'capacity'

    X = final_df[features]
    y = final_df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale the features for better model performance
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Initialize and train the Random Forest model
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)
    
    # Save the trained model and the scaler for use in the web app
    joblib.dump(model, 'rf_battery_model.joblib')
    joblib.dump(scaler, 'scaler.joblib')
    
    print("\nFinal, intelligent model training complete! New model and scaler saved.")
    print("You can now run 'python app.py' to start the web application.")

if __name__ == '__main__':
    train_final_intelligent_model()

