import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import random

model = tf.keras.models.load_model('seismic_ai_model.keras')

def get_ricker_wavelet(hz, length, dt=0.004):
    t = np.linspace(-length/2, (length-dt)/2, int(length/dt))
    y = (1.0 - 2.0*(np.pi**2)*(hz**2)*(t**2)) * np.exp(-(np.pi**2)*(hz**2)*(t**2))
    return y

def create_random_model():
    nz, nx = 100, 100
    velocity = np.full((nz, nx), 2000)
    
    basement_top = random.randint(40, 80)
    velocity[basement_top:, :] = 3000

    salt_width = random.randint(10, 30)
    salt_height = random.randint(10, 30)
    x_start = random.randint(0, nx - salt_width)
    z_start = random.randint(0, nz - salt_height)
    
    velocity[z_start : z_start + salt_height, x_start : x_start + salt_width] = 4500
    return velocity

wavelet = get_ricker_wavelet(hz=20, length=0.100, dt=0.001)

# 1. Generate a "Mystery" Earth Model
true_velocity = create_random_model()

# 2. Simulate the Seismic Data (The Input)
well_data = true_velocity[:, 50]
rc_series = np.diff(well_data, prepend=well_data[0]) * 0.5
trace = np.convolve(rc_series, wavelet, mode='same')

# 3. Ask the AI to Predict
# Prepare input: Normalize and reshape to (1, 100)
input_trace = trace / np.max(np.abs(trace))
input_trace = input_trace.reshape(1, 100)

prediction = model.predict(input_trace)

# 4. Convert Prediction back to Velocity (m/s)
predicted_velocity = prediction.reshape(100, 100) * 4500.0

# 5. Visualization
plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(true_velocity, cmap='jet', vmin=2000, vmax=4500)
plt.title("1. The Truth (Hidden)")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.plot(trace, np.arange(100), color='black')
plt.ylim(100, 0)
plt.title("2. AI Input (Seismic)")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(predicted_velocity, cmap='jet', vmin=2000, vmax=4500)
plt.title("3. AI Prediction")
plt.axis('off')

plt.tight_layout()
plt.show()