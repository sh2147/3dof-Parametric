import numpy as np
from scipy.optimize import root
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from tqdm import tqdm

# ------------------------------------------------------------
# System of equations
# ------------------------------------------------------------
def equations(vars, omega1, omega2, omega3, sigma_d, Gamma1, Gamma2, Gamma3,
              Lambda, mu, F, gamma, sigma_p, sigma_p2, kappa):

    a1, a2, a3, theta1, theta2, theta3 = vars

    eq1 = (omega1 * a1 * sigma_d - Gamma1 * a1 - Lambda * a2 * np.cos(theta1 - theta2)
           - kappa * Lambda * a3 * np.cos(theta1 - theta3)
           - mu * (3/8) * a1**3 + F * np.cos(theta1))

    eq2 = -gamma * a1 * omega1 - Lambda * a2 * np.sin(theta1 - theta2) \
          - kappa * Lambda * a3 * np.sin(theta1 - theta3) + F * np.sin(theta1)

    eq3 = omega2 * a2 * (sigma_d + sigma_p) - Gamma2 * a2 \
          - Lambda * a1 * np.cos(theta2 - theta1) \
          - Lambda * a3 * np.cos(theta2 - theta3)

    eq4 = -gamma * a2 * omega2 - Lambda * a1 * np.sin(theta2 - theta1) \
          - Lambda * a3 * np.sin(theta2 - theta3)

    eq5 = omega3 * a3 * (sigma_d + sigma_p2) - Gamma3 * a3 \
          - kappa * Lambda * a1 * np.cos(theta3 - theta1) \
          - Lambda * a2 * np.cos(theta3 - theta2)

    eq6 = -gamma * a3 * omega3 - Lambda * a1 * np.sin(theta3 - theta1) \
          - kappa * Lambda * a2 * np.sin(theta3 - theta2)

    return [eq1, eq2, eq3, eq4, eq5, eq6]


# ------------------------------------------------------------
# Parameter values (constant)
# ------------------------------------------------------------
omega1 = 104.338e3
omega2 = 105.59e3
omega3 = 106.7e3

mu = 0e13
F = 0.1
gamma = 0.005
kappa = 0.8

sigma_p  = -0.05
sigma_p2 = -0.1

# ------------------------------------------------------------
# Sweep ranges
# ------------------------------------------------------------
sigma_d_range = np.linspace(-0.3, 1, 300)
intensity_range = np.linspace(0, 3, 60)

# 2D result matrix
a1_map = np.zeros((len(intensity_range), len(sigma_d_range)))

# ------------------------------------------------------------
# Initial guesses
# ------------------------------------------------------------
initial_guess     = [0.1, 0.1, 0.1, 0, 0, 0]
initial_zero      = [0, 0, 0, 0, 0, 0]
initial_fallback  = [0.001, 0.2, 0.2, 0.001, 0.001, 0.1]


# ------------------------------------------------------------
# Helper solver
# ------------------------------------------------------------
def solve_once(sigma_d, intensity):
    Gamma1 = intensity * 3000
    Gamma2 = intensity * 1500
    Gamma3 = intensity * 3000
    Lambda = intensity * 5000

    # Try normal guess
    sol = root(equations, initial_guess,
               args=(omega1, omega2, omega3, sigma_d,
                     Gamma1, Gamma2, Gamma3,
                     Lambda, mu, F, gamma, sigma_p, sigma_p2, kappa))

    if sol.success:
        return sol.x

    # Try zero guess
    sol = root(equations, initial_zero,
               args=(omega1, omega2, omega3, sigma_d,
                     Gamma1, Gamma2, Gamma3,
                     Lambda, mu, F, gamma, sigma_p, sigma_p2, kappa))
    if sol.success:
        return sol.x

    # Try fallback
    sol = root(equations, initial_fallback,
               args=(omega1, omega2, omega3, sigma_d,
                     Gamma1, Gamma2, Gamma3,
                     Lambda, mu, F, gamma, sigma_p, sigma_p2, kappa))
    if sol.success:
        return sol.x

    return [np.nan]*6


# ------------------------------------------------------------
# FULL 2D SWEEP WITH PROGRESS BAR
# ------------------------------------------------------------
print("Running 2D sweep (intensity × sigma_d)...")

for i, intensity in enumerate(tqdm(intensity_range, desc="Intensity Sweep")):
    for j, sigma_d in enumerate(sigma_d_range):
        sol = solve_once(sigma_d, intensity)
        a1_map[i, j] = np.abs(sol[0])


# ------------------------------------------------------------
# Peak detection for each intensity
# ------------------------------------------------------------
peak_positions = []       # sigma_d location of peaks
peak_intensities = []     # intensity value repeated for plot
peak_values = []          # peak heights

for i in range(len(intensity_range)):
    row = a1_map[i, :]

    # find all peaks
    peaks, _ = find_peaks(row)

    # require at least 1 peak; choose strongest if needed
    if len(peaks) == 0:
        pk = np.argmax(row)
        peaks = [pk]

    # sort by amplitude, take up to max 3
    peaks_sorted = peaks[np.argsort(row[peaks])][::-1][:3]

    for pk in peaks_sorted:
        peak_positions.append(sigma_d_range[pk])
        peak_intensities.append(intensity_range[i])
        peak_values.append(row[pk])


# ------------------------------------------------------------
# Plot heatmap + peak overlay
# ------------------------------------------------------------
plt.figure(figsize=(12, 6))

plt.imshow(a1_map, extent=[sigma_d_range[0], sigma_d_range[-1],
                           intensity_range[0], intensity_range[-1]],
           origin='lower', aspect='auto',
           cmap='inferno')

plt.colorbar(label="|a₁|")
plt.xlabel("σ_d")
plt.ylabel("Intensity")
plt.title("Heatmap of a1 with Peak Locations Labeled")

# Plot peaks
plt.scatter(peak_positions, peak_intensities,
            facecolors='none', edgecolors='white', s=60, linewidths=1.2)

# Label peaks
for x, y in zip(peak_positions, peak_intensities):
    plt.text(x, y, "Peak", color='white', fontsize=7,
             ha='center', va='bottom')

plt.tight_layout()
plt.show()
