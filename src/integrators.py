from numba import njit
from lorenz import lorenz


@njit
def rk4_step(u, dt, sigma, rho, beta):

    k1 = lorenz(u, sigma, rho, beta)

    k2 = lorenz(
        u + dt * k1 / 2,
        sigma, rho, beta
    )

    k3 = lorenz(
        u + dt * k2 / 2,
        sigma, rho, beta
    )

    k4 = lorenz(
        u + dt * k3,
        sigma, rho, beta
    )

    return u + dt / 6 * (
        k1 + 2*k2 + 2*k3 + k4
    )
