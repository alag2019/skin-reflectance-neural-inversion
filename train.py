"""Make the Monte Carlo training set and train the network. Writes network.npz (about a minute)."""
import numpy as np
from scipy.stats import qmc
from drs_mc import reflectance, white_mc
from neural import Network

EDGES = np.array([0.2, 0.4, 0.6, 0.85, 1.15, 1.5, 2.0])           # detector rings (mm)
SDS = 0.5 * (EDGES[1:] + EDGES[:-1])
MUA, MUSP = (0.004, 2.0), (0.6, 7.0)                              # range covered (1/mm)


def dataset(w, n, seed):
    """Latin-hypercube samples (uniform in the logarithm) and their Monte Carlo log reflectance."""
    k = w["r"] < EDGES[-1] * MUSP[1]
    w = dict(w, r=w["r"][k], L=w["L"][k])                       # only photons that can reach a detector
    X = qmc.scale(qmc.LatinHypercube(2, rng=np.random.default_rng(seed)).random(n), *np.log([[MUA[0], MUSP[0]], [MUA[1], MUSP[1]]]))
    return X, np.log([reflectance(w, *np.exp(x), EDGES) for x in X])


if __name__ == "__main__":
    w = white_mc(200_000, seed=1)
    X, Y = dataset(w, 800, 0)
    net = Network([2, 24, 24, SDS.size])
    print(f"training error {100*net.fit(X, Y):.2f} %")
    net.save("network.npz")
    Xt, Yt = dataset(white_mc(100_000, seed=2), 200, 9)            # fresh photons and tissues
    print("test error per detector (%):", np.round(100 * np.sqrt(np.mean((net(Xt) - Yt)**2, 0)), 2))
