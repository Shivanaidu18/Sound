import os
import numpy as np
import librosa
import pickle
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

# Ensure upload dir exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load Model
MODEL_PATH = "model.pkl"
model = None

# Danger Categories Mapping
DANGER_LEVELS = {
    # Danger
    'glass_breaking': 'DANGER',
    'gunshot': 'DANGER',
    'crying_baby': 'DANGER',  # Could be distress
    'siren': 'DANGER',
    'fireworks': 'DANGER', # Can be confused with gunshot
    'chainsaw': 'DANGER',
    'dog': 'WARNING', # Aggressive dog?
    'heliocopter': 'WARNING',
    
    # Warning
    'thunderstorm': 'WARNING',
    'engine': 'WARNING',
    'coughing': 'WARNING',
    'sneezing': 'WARNING',
    'car_horn': 'WARNING',
    'train': 'WARNING',
    'airplane': 'WARNING',
    
    # Safe / Neutral (Everything else defaults to Safe if not listed)
    'chirping_birds': 'SAFE',
    'rain': 'SAFE',
    'clapping': 'SAFE',
    'rooster': 'SAFE',
    'sea_waves': 'SAFE',
    'crickets': 'SAFE',
    'frog': 'SAFE',
    'cat': 'SAFE',
    'hen': 'SAFE',
    'pig': 'SAFE',
    'sheep': 'SAFE',
    'cow': 'SAFE',
    'brushing_teeth': 'SAFE',
    'keyboard_typing': 'SAFE',
    'footsteps': 'SAFE'
}

SUGGESTIONS = {
    'DANGER': "Immediate action recommended! Move away from the source or seek safety.",
    'WARNING': "Be cautious. Pay attention to your surroundings.",
    'SAFE': "Environment appears safe. You are good to stay."
}

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
        print("Model loaded successfully.")
    else:
        print("Model file not found. Please train the model first.")

def extract_features(file_path):
    try:
        audio, sample_rate = librosa.load(file_path, res_type='soxr_hq') 
        
        # MFCCs
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        mfccs_mean = np.mean(mfccs.T, axis=0)
        
        # Chroma
        stft = np.abs(librosa.stft(audio))
        chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sample_rate).T, axis=0)
        
        # Spectral Contrast
        contrast = np.mean(librosa.feature.spectral_contrast(S=stft, sr=sample_rate).T, axis=0)
        
        # Tonnetz
        tonnetz = np.mean(librosa.feature.tonnetz(y=librosa.effects.harmonic(audio), sr=sample_rate).T, axis=0)
        
        # Combine
        return np.hstack([mfccs_mean, chroma, contrast, tonnetz]), None
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None, str(e) # Return tuple with error message

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        load_model()
        if model is None:
             return jsonify({'error': 'Model not loaded'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Feature Extraction
        features, error_msg = extract_features(filepath)
        if features is None:
             return jsonify({'error': f'Could not process audio file: {error_msg}'}), 400
        
        # Predict
        features = features.reshape(1, -1)
        try:
            prediction_index = model.predict(features)[0] 
        except ValueError as e:
            print(f"Prediction Error: {e}")
            return jsonify({'error': 'Model incompatibility detected. The model is still training. Please wait for training to complete and then restart the app.'}), 503
        except Exception as e:
            print(f"Unexpected Prediction Error: {e}")
            return jsonify({'error': f'Prediction failed: {str(e)}'}), 500 # Check if model predicts index or label
        # If model was trained on strings, prediction is string.
        # In model_train.py, I used row['category'] which is string.
        predicted_class = prediction_index
        
        # Determine Danger Level
        danger_level = DANGER_LEVELS.get(predicted_class, 'SAFE')
        suggestion = SUGGESTIONS.get(danger_level, SUGGESTIONS['SAFE'])

        # Determine Hearing Safety
        safety_status = "Safe"
        if danger_level == 'DANGER':
            safety_status = "High Risk (Harmful)"
        elif danger_level == 'WARNING':
            safety_status = "Moderate Risk"

        return jsonify({
            'class': predicted_class,
            'danger_level': danger_level,
            'hearing_safety': safety_status,
            'suggestion': suggestion,
            'file_url': f"/static/uploads/{filename}"
        })

if __name__ == '__main__':
    load_model()
    app.run(debug=True)
