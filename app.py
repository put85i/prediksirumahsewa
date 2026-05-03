# =============================================================================
# FLASK APP — Prediksi Harga Sewa Rumah India (Backpropagation)
# Jalankan: python app.py
# Buka    : http://127.0.0.1:5000
# =============================================================================

from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import os, json, threading

app = Flask(__name__)

# ---- Global model state ----
model_state = {
    'trained': False,
    'weights': [],
    'biases': [],
    'mean_X': [], 'std_X': [],
    'mean_y': 0.0, 'std_y': 1.0,
    'loss_history': [],
    'val_loss_history': [],
    'metrics': {},
    'layer_sizes': [],
}

# =============================================================================
# BACKPROPAGATION NN (NumPy dari nol)
# =============================================================================

def relu(Z):        return np.maximum(0, Z)
def relu_d(Z):      return (Z > 0).astype(float)

def forward(X, weights, biases):
    activations, z_values = [X], []
    A = X
    for i, (W, b) in enumerate(zip(weights, biases)):
        Z = A @ W + b
        z_values.append(Z)
        A = relu(Z) if i < len(weights) - 1 else Z
        activations.append(A)
    return activations, z_values

def backward(activations, z_values, weights, y_true):
    m = activations[0].shape[0]
    dA = 2 * (activations[-1] - y_true) / m
    gW_list, gb_list = [], []

    for i in reversed(range(len(weights))):
        Z, A_prev = z_values[i], activations[i]
        dZ = dA if i == len(weights) - 1 else dA * relu_d(Z)
        gW_list.insert(0, A_prev.T @ dZ / m)
        gb_list.insert(0, np.mean(dZ, axis=0, keepdims=True))
        if i > 0:
            dA = dZ @ weights[i].T

    return gW_list, gb_list

def train_model(X_train, y_train, X_val, y_val, layer_sizes, lr, epochs, batch_size):
    np.random.seed(42)
    weights, biases = [], []
    for i in range(len(layer_sizes) - 1):
        W = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2.0 / layer_sizes[i])
        b = np.zeros((1, layer_sizes[i+1]))
        weights.append(W); biases.append(b)

    loss_hist, val_hist = [], []
    n = X_train.shape[0]

    for epoch in range(1, epochs + 1):
        idx = np.random.permutation(n)
        X_s, y_s = X_train[idx], y_train[idx]
        ep_loss = 0
        batches = 0
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            Xb, yb = X_s[start:end], y_s[start:end]
            acts, zvs = forward(Xb, weights, biases)
            gW, gb = backward(acts, zvs, weights, yb)
            for i in range(len(weights)):
                weights[i] -= lr * gW[i]
                biases[i]  -= lr * gb[i]
            ep_loss += np.mean((acts[-1] - yb) ** 2)
            batches += 1

        loss_hist.append(ep_loss / max(1, batches))
        acts_val, _ = forward(X_val, weights, biases)
        val_hist.append(float(np.mean((acts_val[-1] - y_val) ** 2)))

    return weights, biases, loss_hist, val_hist

def predict_single(x_raw, weights, biases, mean_X, std_X, mean_y, std_y):
    x_arr = np.array(x_raw).reshape(1, -1)
    x_norm = (x_arr - np.array(mean_X)) / (np.array(std_X) + 1e-8)
    acts, _ = forward(x_norm, weights, biases)
    pred_norm = acts[-1][0, 0]
    return float(pred_norm * std_y + mean_y)

# =============================================================================
# ROUTES
# =============================================================================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/train', methods=['POST'])
def train():
    global model_state
    data = request.get_json()

    lr         = float(data.get('lr', 0.01))
    epochs     = int(data.get('epochs', 200))
    hidden     = int(data.get('hidden', 16))
    batch_size = int(data.get('batch_size', 32))

    # Load dataset
    csv_path = os.path.join(os.path.dirname(__file__), '..', 'Metro_House_Rent.csv')
    if not os.path.exists(csv_path):
        csv_path = 'Metro_House_Rent.csv'

    try:
        df = pd.read_csv(csv_path)
        df['furniture_enc'] = df['furniture'].map({'not furnished': 0, 'furnished': 1})
        df['animal_enc']    = df['animal_allowance'].map({'not acept': 0, 'acept': 1})
        df = df.dropna(subset=['furniture_enc', 'animal_enc'])

        feature_cols = ['rooms', 'bathroom', 'parking_spaces', 'furniture_enc', 'animal_enc']
        X = df[feature_cols].values.astype(float)
        y = df['rent_amount'].values.reshape(-1, 1).astype(float)

        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        X_sc = scaler_X.fit_transform(X)
        y_sc = scaler_y.fit_transform(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X_sc, y_sc, test_size=0.2, random_state=42
        )

        layer_sizes = [5, hidden, max(8, hidden // 2), 1]
        weights, biases, loss_hist, val_hist = train_model(
            X_train, y_train, X_test, y_test,
            layer_sizes, lr, epochs, batch_size
        )

        # Evaluasi
        acts, _ = forward(X_test, weights, biases)
        y_pred  = scaler_y.inverse_transform(acts[-1])
        y_act   = scaler_y.inverse_transform(y_test)
        rmse    = float(np.sqrt(mean_squared_error(y_act, y_pred)))
        r2      = float(r2_score(y_act, y_pred))
        mae     = float(np.mean(np.abs(y_act - y_pred)))

        # Simpan state
        model_state.update({
            'trained':           True,
            'weights':           [w.tolist() for w in weights],
            'biases':            [b.tolist() for b in biases],
            'mean_X':            scaler_X.mean_.tolist(),
            'std_X':             scaler_X.scale_.tolist(),
            'mean_y':            float(scaler_y.mean_[0]),
            'std_y':             float(scaler_y.scale_[0]),
            'loss_history':      [float(v) for v in loss_hist],
            'val_loss_history':  val_hist,
            'layer_sizes':       layer_sizes,
            'metrics':           {
                'rmse':     round(rmse, 2),
                'r2':       round(r2, 4),
                'mae':      round(mae, 2),
                'n_train':  int(X_train.shape[0]),
                'n_test':   int(X_test.shape[0]),
                'final_loss': round(loss_hist[-1], 5),
            }
        })

        return jsonify({'status': 'ok', 'metrics': model_state['metrics'],
                        'loss': loss_hist, 'val_loss': val_hist})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    global model_state
    if not model_state['trained']:
        return jsonify({'status': 'error', 'message': 'Model belum dilatih'}), 400

    data = request.get_json()
    rooms   = float(data.get('rooms', 2))
    bath    = float(data.get('bathroom', 2))
    park    = float(data.get('parking', 1))
    furn    = float(data.get('furniture', 0))
    anim    = float(data.get('animal', 0))

    weights = [np.array(w) for w in model_state['weights']]
    biases  = [np.array(b) for b in model_state['biases']]

    pred = predict_single(
        [rooms, bath, park, furn, anim],
        weights, biases,
        model_state['mean_X'], model_state['std_X'],
        model_state['mean_y'], model_state['std_y']
    )
    pred = max(1000, pred)
    return jsonify({'status': 'ok', 'prediction': round(pred, 0)})

if __name__ == '__main__':
    app.run(debug=True)