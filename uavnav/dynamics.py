"""Point-mass (double integrator) UAV model and a rough power model."""
import numpy as np

DT = 0.25  # control period (s)

# Rough multirotor power model (1.5 kg), only for relative comparison between methods:
# P = P_hover * (||u + g|| / g)^1.5 (momentum theory) + m * g * max(v_z, 0).
MASS, GRAVITY, P_HOVER = 1.5, 9.81, 150.0

# Công thức tính vận tốc và vị trí của UAV trong không gian 3D
def step(p, v, u, dt):
    """One double-integrator step: p+ = p + dt v + dt^2/2 u, v+ = v + dt u."""
    return p + dt * v + 0.5 * dt * dt * u, v + dt * u

# Công thức tính năng lượng tiêu thụ của UAV khi thực hiện một bước điều khiển u, trong một khoảng thời gian dt
# UAV: nặng 1.5kg, lực nâng 150W, trọng lực 9.81 m/s^2
def energy_increment(u, vz_before, vz_after, dt):
    """Energy (J) spent during one control period."""
    thrust = np.linalg.norm(np.asarray(u, float) + np.array([0, 0, GRAVITY])) / GRAVITY
    return dt * (P_HOVER * thrust ** 1.5 + MASS * GRAVITY * max(0.5 * (vz_before + vz_after), 0.0))
