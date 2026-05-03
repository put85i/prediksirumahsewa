# =============================================================================
# Implementasi Jaringan Saraf Tiruan dengan Backpropagation
# untuk Prediksi Harga Sewa Rumah di Kota-Kota India
#
# Dataset : Metro_House_Rent.csv
# Target  : rent_amount (harga sewa murni, tanpa pajak & asuransi)
# Fitur   : rooms, bathroom, parking_spaces, furniture, animal_allowance
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# -----------------------------------------------------------------------------
# 1. IMPORT & LOAD DATASET
# -----------------------------------------------------------------------------
print("=" * 60)
print("  BACKPROPAGATION — Prediksi Harga Sewa Rumah India")
print("=" * 60)

df = pd.read_csv('Metro_House_Rent.csv')
print(f"\n[INFO] Dataset dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")
print(f"[INFO] Kolom: {list(df.columns)}")

# -----------------------------------------------------------------------------
# 2. PREPROCESSING DATA
# -----------------------------------------------------------------------------
df['furniture_enc'] = df['furniture'].map({'not furnished': 0, 'furnished': 1})
df['animal_enc']    = df['animal_allowance'].map({'not acept': 0, 'acept': 1})

feature_cols = ['rooms', 'bathroom', 'parking_spaces', 'furniture_enc', 'animal_enc']
target_col   = 'rent_amount'

X = df[feature_cols].values
y = df[target_col].values.reshape(-1, 1)

print(f"\n[INFO] Fitur input  : {feature_cols}")
print(f"[INFO] Target output: {target_col}")
print(f"[INFO] Rentang target: {int(y.min()):,} — {int(y.max()):,} INR")

# -----------------------------------------------------------------------------
# 3. NORMALISASI & SPLIT DATA
# -----------------------------------------------------------------------------
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_scaled, test_size=0.2, random_state=42
)

print(f"\n[INFO] Data training : {X_train.shape[0]} sampel")
print(f"[INFO] Data testing  : {X_test.shape[0]} sampel")

# -----------------------------------------------------------------------------
# 4. MODEL BACKPROPAGATION (NumPy dari nol)
#    Arsitektur: 5 -> 16 -> 12 -> 8 -> 1
#    Aktivasi  : ReLU (hidden), Linear (output)
# -----------------------------------------------------------------------------

class BackpropagationNN:
    def __init__(self, layer_sizes, learning_rate=0.01):
        self.layer_sizes   = layer_sizes
        self.learning_rate = learning_rate
        self.weights       = []
        self.biases        = []
        self.loss_history  = []

        for i in range(len(layer_sizes) - 1):
            fan_in = layer_sizes[i]
            W = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2.0 / fan_in)
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(W)
            self.biases.append(b)

        print(f"\n[MODEL] Arsitektur   : {' -> '.join(map(str, layer_sizes))}")
        print(f"[MODEL] Learning rate: {learning_rate}")
        total = sum(w.size + b.size for w, b in zip(self.weights, self.biases))
        print(f"[MODEL] Total params : {total:,}")

    @staticmethod
    def relu(Z):
        return np.maximum(0, Z)

    @staticmethod
    def relu_derivative(Z):
        return (Z > 0).astype(float)

    def forward(self, X):
        self.activations = [X]
        self.z_values    = []
        A = X
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            Z = A @ W + b
            self.z_values.append(Z)
            A = self.relu(Z) if i < len(self.weights) - 1 else Z
            self.activations.append(A)
        return A

    def backward(self, X, y_true):
        m = X.shape[0]
        dA = 2 * (self.activations[-1] - y_true) / m
        grad_W_list, grad_b_list = [], []

        for i in reversed(range(len(self.weights))):
            Z      = self.z_values[i]
            A_prev = self.activations[i]
            dZ     = dA if i == len(self.weights) - 1 else dA * self.relu_derivative(Z)
            dW     = A_prev.T @ dZ / m
            db     = np.mean(dZ, axis=0, keepdims=True)
            grad_W_list.insert(0, dW)
            grad_b_list.insert(0, db)
            if i > 0:
                dA = dZ @ self.weights[i].T

        return grad_W_list, grad_b_list

    def update_weights(self, gW, gb):
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * gW[i]
            self.biases[i]  -= self.learning_rate * gb[i]

    def fit(self, X_train, y_train, epochs=200, batch_size=32,
            X_val=None, y_val=None, verbose=True):
        n = X_train.shape[0]
        val_loss_history = []
        print(f"\n[TRAIN] Mulai training — {epochs} epoch, batch {batch_size}")
        print("-" * 50)

        for epoch in range(1, epochs + 1):
            idx = np.random.permutation(n)
            X_s, y_s = X_train[idx], y_train[idx]
            epoch_loss = 0
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                Xb, yb = X_s[start:end], y_s[start:end]
                self.forward(Xb)
                gW, gb = self.backward(Xb, yb)
                self.update_weights(gW, gb)
                epoch_loss += np.mean((self.activations[-1] - yb) ** 2)

            avg_loss = epoch_loss / max(1, n // batch_size)
            self.loss_history.append(avg_loss)

            val_loss = None
            if X_val is not None:
                vp = self.forward(X_val)
                val_loss = np.mean((vp - y_val) ** 2)
                val_loss_history.append(val_loss)

            if verbose and (epoch % 25 == 0 or epoch == 1 or epoch == epochs):
                vs = f" | val_loss: {val_loss:.5f}" if val_loss else ""
                print(f"  Epoch {epoch:>4}/{epochs} | train_loss: {avg_loss:.5f}{vs}")

        print("-" * 50)
        print(f"[TRAIN] Selesai. Loss akhir: {self.loss_history[-1]:.5f}")
        return val_loss_history

    def predict(self, X):
        return self.forward(X)

# -----------------------------------------------------------------------------
# 5. TRAIN MODEL
# -----------------------------------------------------------------------------
np.random.seed(42)
model = BackpropagationNN(layer_sizes=[5, 16, 12, 8, 1], learning_rate=0.01)
val_losses = model.fit(X_train, y_train, epochs=200, batch_size=32,
                       X_val=X_test, y_val=y_test, verbose=True)

# -----------------------------------------------------------------------------
# 6. EVALUASI MODEL
# -----------------------------------------------------------------------------
y_pred_scaled = model.predict(X_test)
y_pred        = scaler_y.inverse_transform(y_pred_scaled)
y_actual      = scaler_y.inverse_transform(y_test)

mse  = mean_squared_error(y_actual, y_pred)
rmse = np.sqrt(mse)
r2   = r2_score(y_actual, y_pred)
mae  = np.mean(np.abs(y_actual - y_pred))

print("\n" + "=" * 60)
print("  EVALUASI MODEL")
print("=" * 60)
print(f"  MSE  : {mse:>18,.2f}")
print(f"  RMSE : {rmse:>15,.2f} INR")
print(f"  MAE  : {mae:>15,.2f} INR")
print(f"  R2   : {r2:>18.4f}")
print("=" * 60)

# -----------------------------------------------------------------------------
# 7. VISUALISASI
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle('Backpropagation — Prediksi Harga Sewa Rumah India', fontsize=13, fontweight='bold')

axes[0].plot(model.loss_history, label='Training Loss', color='#2196F3', linewidth=2)
if val_losses:
    axes[0].plot(val_losses, label='Validation Loss', color='#FF5722', linewidth=2, linestyle='--')
axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('MSE Loss')
axes[0].set_title('Training & Validation Loss'); axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].scatter(y_actual, y_pred, alpha=0.4, color='#2196F3', s=10)
mn, mx = float(y_actual.min()), float(y_actual.max())
axes[1].plot([mn, mx], [mn, mx], 'r--', linewidth=2, label='Garis ideal')
axes[1].set_xlabel('Harga Aktual (INR)'); axes[1].set_ylabel('Harga Prediksi (INR)')
axes[1].set_title(f'Actual vs Predicted (R2 = {r2:.3f})'); axes[1].legend(); axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('hasil_evaluasi.png', dpi=150, bbox_inches='tight')
print("\n[INFO] Grafik disimpan: hasil_evaluasi.png")

# -----------------------------------------------------------------------------
# 8. PREDIKSI DATA BARU
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("  PREDIKSI DATA BARU")
print("=" * 60)

new_data = np.array([
    [3, 2, 1, 1, 1],
    [2, 1, 0, 0, 0],
    [4, 3, 2, 1, 0],
])
new_scaled  = scaler_X.transform(new_data)
pred_scaled = model.predict(new_scaled)
predictions = scaler_y.inverse_transform(pred_scaled)

labels = [
    "3 kamar | furnished     | hewan diterima    ",
    "2 kamar | tdk furnished | hewan tdk diterima",
    "4 kamar | furnished     | hewan tdk diterima",
]
for label, pred in zip(labels, predictions):
    print(f"  {label}  ->  Rs {int(pred[0]):>10,} / bulan")

print("=" * 60)
print("\n[SELESAI] Model backpropagation berhasil!")