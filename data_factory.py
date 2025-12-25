import numpy as np
import random
import matplotlib.pyplot as plt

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
plt.figure(figsize=(10, 12))

for i in range(5):
    velocity = create_random_model()
    
    well_data = velocity[:, 50]
    
    rc_series = np.diff(well_data, prepend=well_data[0]) * 0.5
    synthetic_trace = np.convolve(rc_series, wavelet, mode='same')
    
    plt.subplot(5, 2, 2*i + 1)
    plt.imshow(velocity, cmap='jet')
    plt.axvline(x=50, color='white', linestyle='--')
    plt.axis('off')
    if i == 0: plt.title("Random Earth Model")

    plt.subplot(5, 2, 2*i + 2)
    plt.plot(synthetic_trace, np.arange(100), color='black')
    plt.fill_betweenx(np.arange(100), 0, synthetic_trace, where=(synthetic_trace>0), color='black')
    plt.ylim(100, 0)
    plt.axis('off')
    if i == 0: plt.title("Synthetic Seismic Trace")

plt.tight_layout()
plt.show()