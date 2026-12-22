import numpy as np
from numba import njit
from integrators import rk4_step


@njit
def average_height(
    rho,
    sigma=10.0,
    beta=8.0/3.0,
    dt=0.01,
    T=1000.0,
    transient=100.0
):
    u = np.array([1.0, 1.0, 1.0])

    n_steps = int(T / dt)
    n_transient = int(transient / dt)

    z_sum = 0.0
    count = 0

    for i in range(n_steps):

        u = rk4_step(u, dt, sigma, rho, beta)

        if i >= n_transient:
            z_sum += u[2]
            count += 1

    return z_sum / count
