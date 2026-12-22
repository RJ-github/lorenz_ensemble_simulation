import numpy as np
import numba as njit


@njit
def lorenz(u, sigma, rho, beta):
    x, y, z, = u

    return np.array([
        sigma * (y - x),
        x * (rho - z) - y,
        x * y - beta * z
        ])
