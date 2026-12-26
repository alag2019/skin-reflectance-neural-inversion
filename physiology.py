"""Skin composition from spatially resolved reflectance spectra, through the trained network."""
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

_T = np.loadtxt(Path(__file__).with_name("haemoglobin.csv"), delimiter=",", skiprows=2)
NAMES = ("blood fraction", "oxygen saturation", "melanosome fraction", "scattering a (1/mm)", "scattering power b")
LOW, HIGH = np.array([1e-4, 0.0, 0.0, 1.0, 0.3]), np.array([0.15, 1.0, 0.05, 6.0, 2.5])


def optics(wl, p, jacobian=False):
    """mua and mus' (1/mm) at wl (nm) for p = NAMES; optionally their derivatives to p."""
    wl = np.asarray(wl, float)
    oxy, deoxy = (np.interp(wl, _T[:, 0], _T[:, i]) / 10 for i in (1, 2))
    mel, u = 6.6e10 * wl**-3.33, wl / 500
    blood = p[1] * oxy + (1 - p[1]) * deoxy
    mua, musp = p[0] * blood + p[2] * mel + 0.005, p[3] * u**-p[4]
    if not jacobian:
        return mua, musp
    z = np.zeros_like(wl)
    return mua, musp, np.stack([blood, p[0] * (oxy - deoxy), mel, z, z]), np.stack([z, z, z, u**-p[4], -musp * np.log(u)])


def forward(net, wl, p):
    """log reflectance, rows = wavelength, columns = source-detector distance."""
    return net(np.log(np.stack(optics(wl, p), 1)))


def invert(net, wl, log_r, starts=4, seed=0):
    """Best composition for measured log reflectance; exact gradients through the network.

    Returns the parameters (order NAMES) and their standard errors.
    """
    def res(p):
        return (forward(net, wl, p) - log_r).ravel()

    def jac(p):
        a, s, da, ds = optics(wl, p, True)
        J = net.with_jacobian(np.log(np.stack([a, s], 1)))[1]          # (wl, 2, sds)
        d = np.stack([da / a, ds / s], 1)                              # (5, 2, wl)
        return np.einsum("wis,piw->wsp", J, d).reshape(-1, 5)

    rng, best = np.random.default_rng(seed), None
    for k in range(starts):
        p0 = LOW + (HIGH - LOW) * (0.3 if k == 0 else rng.uniform(0.1, 0.9, 5))
        r = least_squares(res, p0, jac, bounds=(LOW, HIGH), x_scale=HIGH - LOW)
        if best is None or r.cost < best.cost:
            best = r
    cov = np.linalg.pinv(best.jac.T @ best.jac) * 2 * best.cost / max(log_r.size - 5, 1)
    return best.x, np.sqrt(np.diag(cov))
