import numpy as np
import random
import os

if not os.path.exists('dataset'):
    os.makedirs('dataset')

print("Starting Data Generation Factory...")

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

num_samples = 1000
wavelet = get_ricker_wavelet(hz=20, length=0.100, dt=0.001)

X_data = []
Y_data = []

for i in range(num_samples):
    vel_model = create_random_model()
    
    well_data = vel_model[:, 50]
    rc_series = np.diff(well_data, prepend=well_data[0]) * 0.5
    trace = np.convolve(rc_series, wavelet, mode='same')
    
    X_data.append(trace)
    Y_data.append(vel_model)
    
    if (i+1) % 100 == 0:
        print(f"Generated {i+1}/{num_samples} samples...")

print("Saving files to disk...")

X_array = np.array(X_data)
Y_array = np.array(Y_data)

np.save('dataset/X_data.npy', X_array)
np.save('dataset/Y_data.npy', Y_array)

print("SUCCESS: Dataset created inside 'dataset/' folder!")
print(f"X Shape: {X_array.shape}")
print(f"Y Shape: {Y_array.shape}")