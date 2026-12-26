"""Recover the composition of ten synthetic skins from noisy Monte Carlo spectra."""
import numpy as np
from drs_mc import reflectance, white_mc
from neural import Network
from physiology import HIGH, LOW, NAMES, forward, invert, optics
from train import EDGES, SDS

net, wl, rng = Network.load("network.npz"), np.arange(450, 801, 10.0), np.random.default_rng(3)
w = white_mc(100_000, seed=7)                                      # photons never seen in training
P = rng.uniform([0.01, 0.4, 0.001, 2, 0.8], [0.06, 0.95, 0.015, 4.5, 1.8], (10, 5))
Q = []
for p in P:
    y = np.log([reflectance(w, a, s, EDGES) for a, s in zip(*optics(wl, p))]) + rng.normal(0, 0.01, (wl.size, SDS.size))
    Q.append(invert(net, wl, y)[0])
Q = np.array(Q)
for k, name in enumerate(NAMES):
    print(f"{name:22s} mean absolute error {np.abs(Q[:, k] - P[:, k]).mean():.4f}  (range {np.ptp(P[:, k]):.3f})")
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 5, figsize=(15, 3.4))
    ax[0].semilogy(wl, np.exp(y), ".", ms=4); ax[0].set_prop_cycle(None); ax[0].semilogy(wl, np.exp(forward(net, wl, Q[-1])))
    ax[0].set(xlabel="wavelength (nm)", ylabel="reflectance (1/mm$^2$)", title="dots: data, lines: fit")
    for a, k in zip(ax[1:], (0, 1, 2, 3)):
        a.plot(P[:, k], Q[:, k], "o"); l = [P[:, k].min(), P[:, k].max()]; a.plot(l, l, "k--"); a.set(xlabel="true", ylabel="recovered", title=NAMES[k])
    fig.tight_layout(); fig.savefig("example.png", dpi=120)
except ImportError:
    print("matplotlib not installed: no figure")
