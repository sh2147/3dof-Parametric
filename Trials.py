import numpy as np
from scipy.optimize import root
import matplotlib.pyplot as plt
from tqdm import tqdm  # <-- Import tqdm for progress bar

# ------------------------------
# 3-mode system equations
# ------------------------------
def equations_3mode(vars, omega1, omega2, omega3, omega_d, sigma_p, sigma_p2, Gamma1, Gamma2, Gamma3, Lambda, mu, F, gamma):
    a1, a2, a3, theta1, theta2, theta3 = vars
    eq1 = (omega1 * a1 * omega_d - Gamma1 * a1 - Lambda * a2 * np.cos(theta1 - theta2)
           - Lambda * a3 * np.cos(theta1 - theta3) - mu * (3 / 8) * a1 ** 3 + F * np.cos(theta1))
    eq2 = -gamma * a1 * omega1 - Lambda * a2 * np.sin(theta1 - theta2) - Lambda * a3 * np.sin(theta1 - theta3) + F * np.sin(theta1)
    eq3 = omega2 * a2 * (omega_d + sigma_p) - Gamma2 * a2 - Lambda * a1 * np.cos(theta2 - theta1) - Lambda * a3 * np.cos(theta2 - theta3)
    eq4 = -gamma * a2 * omega2 - Lambda * a1 * np.sin(theta2 - theta1) - Lambda * a3 * np.sin(theta2 - theta3)
    eq5 = omega3 * a3 * (omega_d + sigma_p2) - Gamma3 * a3 - Lambda * a1 * np.cos(theta3 - theta1) - Lambda * a2 * np.cos(theta3 - theta2)
    eq6 = -gamma * a3 * omega3 - Lambda * a1 * np.sin(theta3 - theta1) - Lambda * a2 * np.sin(theta3 - theta2)
    return [eq1, eq2, eq3, eq4, eq5, eq6]

# ------------------------------
# Parameters
# ------------------------------
omega1 = 104.338e3
omega2 = 105.59e3
omega3 = 106.7e3
mu = 0  # linear
F = 1
gamma = 0.001
intensity = 1
Gamma1 = intensity * 1500
Gamma2 = intensity * 1500
Gamma3 = intensity * 1500
Lambda = intensity * 10000

# Grid
sigma_p_range = np.linspace(-1, 1, 100)
sigma_p2_range = np.linspace(-1, 1, 100)
omega_d_range = np.linspace(-0.5, 0.5, 100)

initial_guess = [0.1, 0.1, 0.1, 0, 0, 0]

# ------------------------------
# Arrays to store peak frequencies and amplitudes
# ------------------------------
amp_peaks = np.zeros((100, 100, 3))
freq_peaks = np.zeros((100, 100, 3))

# ------------------------------
# Sweep with progress bar
# ------------------------------
for i, sigma_p in enumerate(tqdm(sigma_p_range, desc="Sweeping sigma_p")):
    for j, sigma_p2 in enumerate(sigma_p2_range):
        a_spectrum = np.zeros((len(omega_d_range), 3))
        freqs = np.zeros((len(omega_d_range), 3))

        guess = initial_guess.copy()
        for k, omega_d in enumerate(omega_d_range):
            sol = root(equations_3mode, guess, args=(omega1, omega2, omega3, omega_d, sigma_p, sigma_p2,
                                                     Gamma1, Gamma2, Gamma3, Lambda, mu, F, gamma))
            if sol.success:
                a1, a2, a3, theta1, theta2, theta3 = sol.x
                a_spectrum[k, :] = [abs(a1), abs(a2), abs(a3)]
                freqs[k, :] = [omega1 + omega_d, omega2 + omega_d + sigma_p, omega3 + omega_d + sigma_p2]
                guess = sol.x
            else:
                a_spectrum[k, :] = np.nan
                freqs[k, :] = np.nan

        # Detect peaks
        for mode in range(3):
            if np.all(np.isnan(a_spectrum[:, mode])):
                amp_peaks[i, j, mode] = np.nan
                freq_peaks[i, j, mode] = np.nan
            else:
                idx_max = np.nanargmax(a_spectrum[:, mode])
                amp_peaks[i, j, mode] = a_spectrum[idx_max, mode]
                freq_peaks[i, j, mode] = freqs[idx_max, mode]

# ------------------------------
# Plot 6 heatmaps
# ------------------------------
fig, axs = plt.subplots(2, 3, figsize=(18, 10))
titles_amp = ['Amplitude Mode 1', 'Amplitude Mode 2', 'Amplitude Mode 3']
titles_freq = ['Frequency Mode 1', 'Frequency Mode 2', 'Frequency Mode 3']

amp_min, amp_max = np.nanmin(amp_peaks), np.nanmax(amp_peaks)
freq_min, freq_max = np.nanmin(freq_peaks), np.nanmax(freq_peaks)

for mode in range(3):
    im = axs[0, mode].imshow(amp_peaks[:, :, mode],
                             origin='lower',
                             aspect='auto',
                             extent=[sigma_p2_range.min(), sigma_p2_range.max(), sigma_p_range.min(), sigma_p_range.max()],
                             cmap='Reds', vmin=amp_min, vmax=amp_max)
    axs[0, mode].set_xlabel(r'$\omega_{p2}$', fontsize=12)
    axs[0, mode].set_ylabel(r'$\omega_{p}$', fontsize=12)
    axs[0, mode].set_title(titles_amp[mode], fontsize=14)
    fig.colorbar(im, ax=axs[0, mode])

    im2 = axs[1, mode].imshow(freq_peaks[:, :, mode],
                              origin='lower',
                              aspect='auto',
                              extent=[sigma_p2_range.min(), sigma_p2_range.max(), sigma_p_range.min(), sigma_p_range.max()],
                              cmap='Blues', vmin=freq_min, vmax=freq_max)
    axs[1, mode].set_xlabel(r'$\omega_{p2}$', fontsize=12)
    axs[1, mode].set_ylabel(r'$\omega_{p}$', fontsize=12)
    axs[1, mode].set_title(titles_freq[mode], fontsize=14)
    fig.colorbar(im2, ax=axs[1, mode])

plt.tight_layout()
plt.show()
