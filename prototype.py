from flask import Flask, request, jsonify
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd
import numpy as np
from datetime import datetime

app = Flask(__name__)

# ====================
# Load Fingerprint Data dari CSV/XLS
# ====================
FILENAME = 'data_fingerprinting.csv'  # Ganti sesuai file kamu
df = pd.read_csv(FILENAME)

X = df.drop(columns='Lokasi')
y = df['Lokasi']

# Latih model KNN
model = KNeighborsClassifier(n_neighbors=5, p=2, weights='distance', metric='euclidean')
model.fit(X, y)

# ====================
# API Endpoint
# ====================
@app.route('/predict', methods=['POST'])
def predict_location():
    try:
        input_data = request.json
        features = [input_data.get(f'AP{i+1}', 0) for i in range(X.shape[1])]
        features_df = pd.DataFrame([features], columns=X.columns)

        prediction = model.predict(features_df)[0]
        probas = model.predict_proba(features_df)
        confidence = np.max(probas)
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        return jsonify({
            'estimated_location': prediction,
            'confidence': round(float(confidence), 2),
            'timestamp': timestamp
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ====================
# Run the server
# ====================
if __name__ == '__main__':
    app.run(debug=True)