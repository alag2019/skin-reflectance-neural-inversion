"""Monte Carlo reflectance versus source-detector distance, for all optical properties at once."""
import numpy as np


def white_mc(photons=100_000, g=0.8, n=1.4, seed=0, l_max=150.0, r_max=40.0):
    """Trace photons once in a non-absorbing half space with reduced scattering 1.

    Returns exit distance r and path length L in units of 1/mus'. Because lengths scale with
    1/mus' and absorption is a factor exp(-mua*L), this single run serves every tissue.
    """
    rng = np.random.default_rng(seed)
    N, mus = photons, 1 / (1 - g)
    x, y, z = np.zeros(N), np.zeros(N), np.zeros(N)
    ux, uy, uz, L = np.zeros(N), np.zeros(N), np.ones(N), np.zeros(N)
    r_out, l_out = [], []
    while x.size:
        s = -np.log(1 - rng.random(x.size)) / mus
        while True:                                       # surface crossings inside this step
            hit = z + s * uz < 0
            if not hit.any():
                break
            d = np.where(hit, -z / np.where(hit, uz, -1), 0)
            x, y, L, s = x + d * ux, y + d * uy, L + d, s - d
            z = np.where(hit, 0, z)
            c1 = np.abs(uz)
            s2 = n * np.sqrt(np.clip(1 - c1**2, 0, None))
            c2 = np.sqrt(np.clip(1 - s2**2, 0, None))
            R = 0.5 * (((n * c1 - c2) / (n * c1 + c2))**2 + ((n * c2 - c1) / (n * c2 + c1 + 1e-300))**2)
            out = hit & (rng.random(x.size) >= np.where(s2 >= 1, 1, R))
            r_out.append(np.hypot(x[out], y[out])); l_out.append(L[out])
            uz = np.where(hit, -uz, uz)
            x, y, z, ux, uy, uz, L, s = (v[~out] for v in (x, y, z, ux, uy, uz, L, s))
        x, y, z, L = x + s * ux, y + s * uy, z + s * uz, L + s
        k = (L < l_max) & (x * x + y * y < r_max**2)
        x, y, z, ux, uy, uz, L = (v[k] for v in (x, y, z, ux, uy, uz, L))
        u = rng.random(x.size)
        f = (1 - g * g) / (1 - g + 2 * g * u)
        ct = np.clip((1 + g * g - f * f) / (2 * g), -1, 1)
        st, ph = np.sqrt(1 - ct**2), 2 * np.pi * rng.random(x.size)
        cp, sp, q = np.cos(ph), np.sin(ph), np.sqrt(np.clip(1 - uz**2, 0, None))
        v = q < 1e-6
        qs = np.where(v, 1, q)
        ux, uy, uz = (np.where(v, st * cp, st * (ux * uz * cp - uy * sp) / qs + ux * ct),
                      np.where(v, st * sp, st * (uy * uz * cp + ux * sp) / qs + uy * ct),
                      np.where(v, np.sign(uz) * ct, -st * cp * q + uz * ct))
    rs = ((n - 1) / (n + 1))**2
    return dict(r=np.concatenate(r_out), L=np.concatenate(l_out), photons=photons, specular=rs)


def reflectance(w, mua, musp, edges):
    """Reflectance per area (1/mm^2) in the rings `edges` (mm) for mua, musp in 1/mm."""
    h = np.histogram(w["r"] / musp, bins=edges, weights=np.exp(-mua * w["L"] / musp))[0]
    return (1 - w["specular"]) * h / w["photons"] / (np.pi * np.diff(np.asarray(edges)**2))
