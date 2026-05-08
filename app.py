from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os

app = Flask(__name__)

# --- Load the final, intelligent model and scaler ---
try:
    model = joblib.load('rf_battery_model.joblib')
    scaler = joblib.load('scaler.joblib')
    print("Intelligent model and scaler loaded successfully.")
except FileNotFoundError:
    print("FATAL ERROR: Model or scaler not found. Please run train_model.py first.")
    model = None
    scaler = None

# This is the initial capacity of the batteries in the training data
INITIAL_CAPACITY = 1.85 

def get_status_label(capacity):
    """
    Assigns a label based on an ultra-strict health percentage scale to match
    user expectations for what 'aged' means.
    """
    percentage = (capacity / INITIAL_CAPACITY) * 100
    
    if percentage > 95:
        return "Healthy"
    elif percentage > 85:
        return "Good"
    elif percentage > 80:
        return "Fair"
    else: # Anything below 80% is now considered aged
        return "Aged / Replace Soon"

# --- Web App Routes ---
@app.route('/')
def home():
    """Renders the main HTML page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Receives input data, makes a prediction, and returns the result."""
    if not model or not scaler:
        return jsonify({'error': 'Model is not loaded. Please check server logs.'}), 500

    try:
        data = request.get_json()
        
        # Create a numpy array with the features in the correct order for the model
        input_features = np.array([[
            float(data['cycle_number']),
            float(data['start_voltage']),
            float(data['end_voltage']),
            float(data['avg_temp'])
        ]])

        # Scale the features using the loaded scaler
        input_scaled = scaler.transform(input_features)
        
        # Make the prediction
        prediction = model.predict(input_scaled)
        
        predicted_capacity = round(prediction[0], 4)
        status_label = get_status_label(predicted_capacity)

        # Return the result as a JSON object
        return jsonify({
            'predicted_capacity': predicted_capacity,
            'status_label': status_label
        })

    except (ValueError, KeyError) as e:
        return jsonify({'error': f'Invalid or incomplete input data: {e}'}), 400
    except Exception as e:
        return jsonify({'error': f'An unexpected server error occurred: {e}'}), 500

if __name__ == '__main__':
    # Runs the Flask app
    app.run(debug=True)

