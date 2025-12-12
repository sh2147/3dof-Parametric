import numpy as np
from scipy.optimize import root
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# ----------------------------------------------------
# System of equations
# ----------------------------------------------------
def equations(vars, omega1, omega2, omega3, sigma_d, Gamma1, Gamma2,
              Gamma3, Lambda, mu, F, gamma, sigma_p, sigma_p2):
    a1, a2, a3, theta1, theta2, theta3 = vars

    eq1 = (omega1 * a1 * sigma_d - Gamma1 * a1
           - Lambda * a2 * np.cos(theta1 - theta2)
           - kappa * Lambda * a3 * np.cos(theta1 - theta3)
           - mu * (3 / 8) * a1 ** 3
           + F * np.cos(theta1))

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
           - kappa * Lambda * a1 * np.cos(theta3 - theta1)
           - Lambda * a2 * np.cos(theta3 - theta2))

    eq6 = (-gamma * a3 * omega3
           - Lambda * a1 * np.sin(theta3 - theta1)
           - kappa * Lambda * a2 * np.sin(theta3 - theta2))

    return [eq1, eq2, eq3, eq4, eq5, eq6]


# ----------------------------------------------------
# Parameters
# ----------------------------------------------------
omega1 = 104.338e3
omega2 = 105.59e3
omega3 = 106.7e3

mu = 0e13
F = 0.1
gamma = 0.02
kappa = 0.8
scale = 1

intensity = 5
Gamma1 = intensity * 5000
Gamma2 = intensity * 1500
Gamma3 = intensity * 3000
Lambda = intensity * 5000

sigma_p = -0.05
sigma_p2 = -0.1

# Sweep sigma_d
sigma_d_range = np.linspace(-2, 2, 500)

a1_forward = []
theta1_forward = []   # Phase storage

# ----------------------------------------------------
# Initial guesses
# ----------------------------------------------------
initial_guesses_forward = [0.1, 0.1, 0.1, 0, 0, 0]
initial_guesses_zero = [0.0, 0, 0, 0, 0, 0]

# ----------------------------------------------------
# Solve system wrapper
# ----------------------------------------------------
def solve_system(sigma_d, initial_guesses):
    solution = root(equations, initial_guesses,
                    args=(omega1, omega2, omega3, sigma_d,
                          Gamma1, Gamma2, Gamma3,
                          Lambda, mu, F, gamma, sigma_p, sigma_p2))

    if solution.success:
        return solution.x, solution.x
    else:
        # Try zero guess
        solution_zero = root(equations, initial_guesses_zero,
                             args=(omega1, omega2, omega3, sigma_d,
                                   Gamma1, Gamma2, Gamma3,
                                   Lambda, mu, F, gamma, sigma_p, sigma_p2))
        if solution_zero.success:
            return solution_zero.x, solution_zero.x
        else:
            return [np.nan]*6, initial_guesses

# ----------------------------------------------------
# Forward sweep
# ----------------------------------------------------
for sigma_d in sigma_d_range:
    solution, updated_guess = solve_system(sigma_d, initial_guesses_forward)

    a1, a2, a3, theta1, theta2, theta3 = solution

    a1_forward.append(abs(a1)*scale)
    theta1_forward.append(theta1)

    initial_guesses_forward = updated_guess

a1_forward = np.array(a1_forward)
theta1_forward = np.array(theta1_forward)

# Detect peaks in a1
peaks_indices, _ = find_peaks(a1_forward)
peak_values = a1_forward[peaks_indices]
peak_positions = sigma_d_range[peaks_indices]

# ----------------------------------------------------
# Plot amplitude and phase as subplots
# ----------------------------------------------------
# Unwrap theta1 to remove ±2π jumps
theta1_unwrapped = np.unwrap(theta1_forward)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

# Plot amplitude
ax1.plot(sigma_d_range, a1_forward, label=r'$a_1$', color='blue')
ax1.set_ylabel(r'$a_1$', fontsize=14)
ax1.grid(True)
ax1.legend()
ax1.set_title('Amplitude and Unwrapped Phase vs Detuning', fontsize=16)

# Plot unwrapped phase
ax2.plot(sigma_d_range, theta1_unwrapped, color='purple', linewidth=2, label=r'$\theta_1$')
ax2.set_xlabel(r'$\sigma_d$', fontsize=14)
ax2.set_ylabel(r'$\theta_1$ (rad)', fontsize=14)
ax2.grid(True)
ax2.legend()

plt.tight_layout()
plt.show()
