from flask import Flask, render_template, request
import pickle
import threading
import webbrowser
import logging
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

# Load the trained model and label encoders
try:
    model = pickle.load(open('modelra.pkl', 'rb'))  # Ensure 'modelra.pkl' exists
    label_encoders = pickle.load(open('label_encoders.pkl', 'rb'))  # Ensure 'label_encoders.pkl' exists
    logging.info("Model and label encoders loaded successfully.")
except FileNotFoundError as e:
    logging.error(f"Required files not found: {e}")
    model, label_encoders = None, None

@app.route('/')
def home():
    return render_template('index.html')  # Render the frontend form

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not label_encoders:
        error_message = "Model or label encoders are not loaded. Please check the required files."
        logging.error(error_message)
        return render_template('index.html', prediction_text=error_message)

    try:
        # Retrieve and process inputs
        features = []
        categorical_features = ['airline', 'source_city', 'departure_time', 
                                 'arrival_time', 'destination_city', 'class']

        for feature in categorical_features:
            if feature in label_encoders:
                input_value = request.form.get(feature)
                if not input_value:
                    raise ValueError(f"Missing input for {feature}.")
                encoded_value = label_encoders[feature].transform([input_value])[0]
                features.append(encoded_value)
            else:
                raise ValueError(f"Label encoder for {feature} is missing.")

        # Add numeric features
        try:
            stops = int(request.form.get('stops', 0))
            duration = float(request.form.get('duration', 0.0))
            days_left = int(request.form.get('days_left', 0))
        except ValueError as e:
            raise ValueError(f"Invalid numeric input: {e}")

        features.extend([stops, duration, days_left])

        logging.debug(f"Encoded input features: {features}")

        # Prediction
        prediction = model.predict([features])[0]
        predicted_price = round(prediction, 2)
        logging.info(f"Prediction successful. Predicted Price: ₹{predicted_price}")

        return render_template('result.html', predicted_price=predicted_price)

    except Exception as e:
        logging.error(f"Error during prediction: {e}")
        return render_template('index.html', prediction_text=f"Error occurred: {str(e)}")

if __name__ == "__main__":
    # Automatically open the browser
    threading.Timer(1, lambda: webbrowser.open('http://127.0.0.1:5000')).start()
    app.run(debug=True)

