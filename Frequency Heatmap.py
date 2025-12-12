import numpy as np
from scipy.optimize import root
import matplotlib.pyplot as plt
from tqdm import tqdm

# ------------------------------
# Define the 3-mode system
# ------------------------------
def equations_3mode(vars, omega1, omega2, omega3, sigma_d, sigma_p, sigma_p2,
                   Gamma1, Gamma2, Gamma3, Lambda, mu, F, gamma, kappa):
    a1, a2, a3, theta1, theta2, theta3 = vars
    eq1 = (omega1 * a1 * sigma_d - Gamma1 * a1
           - Lambda * a2 * np.cos(theta1 - theta2)
           - kappa * Lambda * a3 * np.cos(theta1 - theta3)
           - mu * (3 / 8) * a1 ** 3 + F * np.cos(theta1))
    eq2 = (-gamma * a1 * omega1
           - Lambda * a2 * np.sin(theta1 - theta2)
           - kappa * Lambda * a3 * np.sin(theta1 - theta3)
           + F * np.sin(theta1))
    eq3 = (omega2 * a2 * (sigma_d + sigma_p) - Gamma2 * a2
           - Lambda * a1 * np.cos(theta2 - theta1)
           - Lambda * a3 * np.cos(theta2 - theta3))
    eq4 = (-gamma * a2 * omega2
           - Lambda * a1 * np.sin(theta2 - theta1)
           - Lambda * a3 * np.sin(theta2 - theta3))
    eq5 = (omega3 * a3 * (sigma_d + sigma_p2) - Gamma3 * a3
           - Lambda * a1 * np.cos(theta3 - theta1)
           - Lambda * a2 * np.cos(theta3 - theta2))
    eq6 = (-gamma * a3 * omega3
           - kappa * Lambda * a1 * np.sin(theta3 - theta1)
           - kappa * Lambda * a2 * np.sin(theta3 - theta2))
    return [eq1, eq2, eq3, eq4, eq5, eq6]


# ------------------------------
# Parameters
# ------------------------------
omega1 = 104.338e3
omega2 = 105.59e3
omega3 = 106.7e3
mu = 1e10
F = 1
gamma = 0.01
kappa = 1

intensity = 1
Gamma1 = intensity * 1500
Gamma2 = intensity * 1500
Gamma3 = intensity * 1500
Lambda = intensity * 10000

# Sweep ranges
sigma_d_range = np.linspace(-0.5, 0.5, 300)
sigma_p_range = np.linspace(-2, 2, 300)
sigma_p2_range = np.linspace(-2, 2, 300)

# ------------------------------
# Initial guesses and fallback
# ------------------------------
initial_guess_main = [0.1, 0.1, 0.1, 0, 0, 0]
initial_guess_zero = [0.0, 0, 0, 0, 0, 0]
initial_guess_fallback = [0.001, 0.2, 0.2, 0.0007, 0.0007, 0.1]

def solve_system(sigma_d, sigma_p, sigma_p2, prev_guess):
    """Robust solver with fallback strategies"""
    # 1st attempt: previous solution
    sol = root(equations_3mode, prev_guess,
               args=(omega1, omega2, omega3, sigma_d, sigma_p, sigma_p2,
                     Gamma1, Gamma2, Gamma3, Lambda, mu, F, gamma, kappa))
    if sol.success:
        return sol.x, sol.x

    # 2nd attempt: zero guess
    sol = root(equations_3mode, initial_guess_zero,
               args=(omega1, omega2, omega3, sigma_d, sigma_p, sigma_p2,
                     Gamma1, Gamma2, Gamma3, Lambda, mu, F, gamma, kappa))
    if sol.success:
        return sol.x, sol.x

    # 3rd attempt: fallback
    sol = root(equations_3mode, initial_guess_fallback,
               args=(omega1, omega2, omega3, sigma_d, sigma_p, sigma_p2,
                     Gamma1, Gamma2, Gamma3, Lambda, mu, F, gamma, kappa))
    if sol.success:
        return sol.x, sol.x

    # Failed
    return [np.nan] * 6, prev_guess


# ------------------------------
# Forward sweep heatmap for sigma_p
# ------------------------------
a1_sigma_p = np.zeros((len(sigma_p_range), len(sigma_d_range)))

pbar = tqdm(total=len(sigma_p_range) * len(sigma_d_range), desc="Sweeping sigma_p")
for i, sigma_p in enumerate(sigma_p_range):
    guess = initial_guess_main.copy()
    for j, sigma_d in enumerate(sigma_d_range):
        solution, guess = solve_system(sigma_d, sigma_p, -0.05, guess)
        a1_sigma_p[i, j] = abs(solution[0]) if not np.isnan(solution[0]) else abs(guess[0])/2
        pbar.update(1)
pbar.close()

# ------------------------------
# Forward sweep heatmap for sigma_p2
# ------------------------------
a1_sigma_p2 = np.zeros((len(sigma_p2_range), len(sigma_d_range)))

pbar = tqdm(total=len(sigma_p2_range) * len(sigma_d_range), desc="Sweeping sigma_p2")
for i, sigma_p2 in enumerate(sigma_p2_range):
    guess = initial_guess_main.copy()
    for j, sigma_d in enumerate(sigma_d_range):
        solution, guess = solve_system(sigma_d, 0.05, sigma_p2, guess)
        a1_sigma_p2[i, j] = abs(solution[0]) if not np.isnan(solution[0]) else abs(guess[0])/2
        pbar.update(1)
pbar.close()

# ------------------------------
# Plot heatmaps
# ------------------------------
fig, axs = plt.subplots(1, 2, figsize=(14, 6))

# Heatmap for sigma_p sweep
im1 = axs[0].imshow(
    a1_sigma_p,
    extent=[sigma_d_range.min(), sigma_d_range.max(), sigma_p_range.min(), sigma_p_range.max()],
    origin='lower',
    aspect='auto',
    cmap='Reds'
)
axs[0].set_xlabel(r'$\sigma_d$', fontsize=14)
axs[0].set_ylabel(r'$\sigma_p$', fontsize=14)
axs[0].set_title(r'Forward Sweep Heatmap: $\sigma_p$', fontsize=16)
fig.colorbar(im1, ax=axs[0], label=r'$a_1$')

# Heatmap for sigma_p2 sweep
im2 = axs[1].imshow(
    a1_sigma_p2,
    extent=[sigma_d_range.min(), sigma_d_range.max(), sigma_p2_range.min(), sigma_p2_range.max()],
    origin='lower',
    aspect='auto',
    cmap='Reds'
)
axs[1].set_xlabel(r'$\sigma_d$', fontsize=14)
axs[1].set_ylabel(r'$\sigma_{p2}$', fontsize=14)
axs[1].set_title(r'Forward Sweep Heatmap: $\sigma_{p2}$', fontsize=16)
fig.colorbar(im2, ax=axs[1], label=r'$a_1$')

plt.tight_layout()
plt.show()
