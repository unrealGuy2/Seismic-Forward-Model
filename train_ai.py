import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

print("Loading dataset...")
X = np.load('dataset/X_data.npy')
Y = np.load('dataset/Y_data.npy')

X_norm = X / np.max(np.abs(X))
Y_norm = Y / 4500.0

model = models.Sequential([
    layers.Input(shape=(100,)),
    layers.Dense(256, activation='relu'),
    layers.Dense(512, activation='relu'),
    layers.Dense(100 * 100, activation='linear'),
    layers.Reshape((100, 100))
])

model.compile(optimizer='adam', loss='mse')

print("Starting training...")
model.fit(X_norm, Y_norm, epochs=50, batch_size=32, validation_split=0.1)

model.save('seismic_ai_model.keras')
print("Model saved as 'seismic_ai_model.keras'")