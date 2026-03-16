"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pywt
from scipy import signal

# -----------------------------
# Load ECG dataset
# -----------------------------
data = pd.read_csv("sub_001_baseline-data_rest-ecg-100hz.csv")
ecg_signal = data.iloc[:,0].values

fs = 360   # sampling frequency (Hz) – adjust based on dataset
t = np.arange(len(ecg_signal)) / fs

# -----------------------------
# Time Domain Analysis
# -----------------------------
mean_val = np.mean(ecg_signal)
std_val = np.std(ecg_signal)
max_val = np.max(ecg_signal)
min_val = np.min(ecg_signal)

print("Time Domain Features")
print("Mean:", mean_val)
print("Standard Deviation:", std_val)
print("Max:", max_val)
print("Min:", min_val)

# Plot ECG Signal
plt.figure(figsize=(12,4))
plt.plot(t, ecg_signal)
plt.title("ECG Signal - Time Domain")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.show()

# -----------------------------
# Wavelet Transform
# -----------------------------
wavelet = 'db4'
level = 5

coeffs = pywt.wavedec(ecg_signal, wavelet, level=level)

# Reconstruction for visualization
reconstructed = pywt.waverec(coeffs, wavelet)

# Plot reconstructed signal
plt.figure(figsize=(12,4))
plt.plot(t, reconstructed)
plt.title("Reconstructed ECG Signal from Wavelet")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.show()

# -----------------------------
# Frequency Domain Analysis
# -----------------------------
freqs, power = signal.welch(ecg_signal, fs)

plt.figure(figsize=(10,4))
plt.semilogy(freqs, power)
plt.title("ECG Power Spectral Density")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Power")
plt.show()

# -----------------------------
# Wavelet Coefficient Visualization
# -----------------------------
plt.figure(figsize=(12,8))
for i, coeff in enumerate(coeffs):
    plt.subplot(len(coeffs),1,i+1)
    plt.plot(coeff)
    plt.title(f'Wavelet Coefficient Level {i}')

plt.tight_layout()
plt.show()"""

import numpy as np
import pandas as pd
import pywt
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from scipy.stats import kurtosis, skew
from scipy.stats import entropy

# ----------------------------------
# Load ECG dataset
# ----------------------------------
data = pd.read_csv("sub_001_baseline-data_rest-ecg-100hz.csv")

print(data.head())   # check dataset

ecg = data.iloc[:,0].dropna().values


fs = 360   # Sampling frequency
t = np.arange(len(ecg)) / fs

# ---------------------------------
# Time Domain Analysis
# ---------------------------------

mean_val = np.mean(ecg)
std_val = np.std(ecg)
max_val = np.max(ecg)
min_val = np.min(ecg)

print("Time Domain Features")
print("Mean:", mean_val)
print("Standard Deviation:", std_val)
print("Max:", max_val)
print("Min:", min_val)

# ----------------------------------
# Bandpass Filter (0.5 – 40 Hz)
# ----------------------------------
def bandpass_filter(signal_data, fs, low=0.5, high=40, order=4):
    
    if len(signal_data) < 30:
        print("Signal too short for filtering")
        return signal_data
    nyquist = 0.5 * fs
    low = low / nyquist
    high = high / nyquist
    b, a = butter(order, [low, high], btype='band')
    filtered = filtfilt(b, a, signal_data)
    return filtered

filtered_ecg = bandpass_filter(ecg, fs)

# ----------------------------------
# Wavelet Denoising
# ----------------------------------
wavelet = 'db4'
coeffs = pywt.wavedec(filtered_ecg, wavelet, level=5)

"""max_level = pywt.dwt_max_level(len(ecg), pywt.Wavelet(wavelet).dec_len)
print("Maximum allowed wavelet level:", max_level)
level = min(5, max_level)
coeffs = pywt.wavedec(filtered_ecg, wavelet, level=level)"""


sigma = np.median(np.abs(coeffs[-1])) / 0.6745
threshold = sigma * np.sqrt(2 * np.log(len(filtered_ecg)))

denoised_coeffs = [pywt.threshold(c, threshold, mode='soft') for c in coeffs]
denoised_ecg = pywt.waverec(denoised_coeffs, wavelet)

# Ensure same length as original ECG
denoised_ecg = denoised_ecg[:len(ecg)]
t = np.arange(len(denoised_ecg)) / fs

# ----------------------------------
# Wavelet Decomposition
# ----------------------------------
coeffs = pywt.wavedec(denoised_ecg, wavelet, level=5)

# coeffs[0] = Approximation
# coeffs[1:] = Detail coefficients

features = {}

# ----------------------------------
# Time Domain Features
# ----------------------------------
features['mean'] = np.mean(denoised_ecg)
features['std'] = np.std(denoised_ecg)
features['variance'] = np.var(denoised_ecg)
features['skewness'] = skew(denoised_ecg)
features['kurtosis'] = kurtosis(denoised_ecg)

# ----------------------------------
# Wavelet Statistical Features
# ----------------------------------
for i, c in enumerate(coeffs):

    features[f'level_{i}_mean'] = np.mean(c)
    features[f'level_{i}_std'] = np.std(c)
    features[f'level_{i}_energy'] = np.sum(c**2)
    features[f'level_{i}_entropy'] = entropy(np.abs(c))

# ----------------------------------
# Energy Distribution
# ----------------------------------
total_energy = np.sum([np.sum(c**2) for c in coeffs])

for i, c in enumerate(coeffs):
    energy = np.sum(c**2)
    features[f'level_{i}_relative_energy'] = energy / total_energy

# ----------------------------------
# Convert to DataFrame
# ----------------------------------
feature_df = pd.DataFrame([features])

print("Extracted Features:")
print(feature_df)

# ----------------------------------
# Visualization
# ----------------------------------

plt.figure(figsize=(12,4))
plt.plot(t, ecg[:len(t)], label="Raw ECG")
plt.plot(t, denoised_ecg, label="Denoised ECG")
plt.legend()
plt.title("ECG Denoising using Wavelet")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")

plt.show()

# ----------------------------------
# Plot Wavelet Coefficients
# ----------------------------------
plt.figure(figsize=(12,8))
for i, c in enumerate(coeffs):
    plt.subplot(len(coeffs),1,i+1)
    plt.plot(c)
    plt.title(f"Wavelet Level {i}")

plt.tight_layout()
plt.show()

print("successfully completed")