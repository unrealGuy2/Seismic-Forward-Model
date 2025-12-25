import numpy as np
import matplotlib.pyplot as plt
t = np.linspace(0, 10, 1000)
A = 1
f = 2 

y_pure = A * np.sin(2 * np.pi * f * t)
noise = np.random.normal(0, 0.5, 1000) 
y_noisy = y_pure + noise
window_size = 10
kernel = np.ones(window_size) / window_size
y_filtered = np.convolve(y_noisy, kernel, mode='same')
plt.figure(figsize=(10, 6))
plt.plot(t, y_noisy, color='grey', alpha=0.5, label='Raw Noisy Data')
plt.plot(t, y_filtered, color='red', linewidth=2, label='Filtered Signal (AI Input)')
plt.plot(t, y_pure, color='cyan', linestyle='--', linewidth=1, label='True Signal')
plt.title(f"Digital Signal Processing: Recovering Data")
plt.legend() 
plt.grid(True, alpha=0.3)
plt.show()