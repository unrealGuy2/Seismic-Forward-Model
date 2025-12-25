import numpy as np
import matplotlib.pyplot as plt

nz = 100
nx = 100
velocity = np.full((nz, nx), 2000)
velocity[50:, :] = 3000
velocity[40:60, 40:60] = 4500

well_loc = 50 
well_data = velocity[:, well_loc] 
depth_axis = np.arange(nz) 

rc_series = np.diff(well_data, prepend=well_data[0]) * 0.5

def get_ricker_wavelet(hz, length, dt=0.004):
    t = np.linspace(-length/2, (length-dt)/2, int(length/dt))
    y = (1.0 - 2.0*(np.pi**2)*(hz**2)*(t**2)) * np.exp(-(np.pi**2)*(hz**2)*(t**2))
    return y

wavelet = get_ricker_wavelet(hz=20, length=0.100, dt=0.001)

synthetic_trace = np.convolve(rc_series, wavelet, mode='same')

plt.figure(figsize=(10, 8))

plt.subplot(1, 3, 1)
plt.imshow(velocity, cmap='jet')
plt.axvline(x=well_loc, color='white', linestyle='--', alpha=0.5)
plt.title("1. The Earth Model")
plt.ylabel("Depth")
plt.xlabel("Distance")

plt.subplot(1, 3, 2)
plt.plot(rc_series, depth_axis, color='blue')
plt.fill_betweenx(depth_axis, 0, rc_series, where=(rc_series>0), color='blue')
plt.fill_betweenx(depth_axis, 0, rc_series, where=(rc_series<0), color='red')
plt.ylim(nz, 0)
plt.title("2. Reflectivity (Spikes)")
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 3)
plt.plot(synthetic_trace, depth_axis, color='black', linewidth=1.5)
plt.fill_betweenx(depth_axis, 0, synthetic_trace, where=(synthetic_trace>0), color='black', alpha=0.5)
plt.ylim(nz, 0)
plt.title("3. Synthetic Seismogram")
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()