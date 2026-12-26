"""Checks of the Monte Carlo, the network derivatives and the inversion."""
import numpy as np
from drs_mc import reflectance, white_mc
from neural import Network
from physiology import forward, invert, optics
from train import dataset

w = white_mc(60_000, g=0.01, n=1.5, seed=0)                        # Giovanelli 1955: 0.2600 for albedo 0.9
musp = 9 * 0.99
R = w["specular"] + (1 - w["specular"]) * np.exp(-1 * w["L"] / musp).sum() / w["photons"]
assert abs(R - 0.2600) < 0.008, R
w = white_mc(100_000, seed=5)
e = np.linspace(0, 100, 401)
assert abs((reflectance(w, 0.1, 1.0, e) * np.pi * np.diff(e**2)).sum() - (1 - w["specular"]) * np.exp(-0.1 * w["L"]).sum() / 1e5) < 1e-6
net = Network.load("network.npz")
x = np.log([[0.1, 2.0]]); y, J = net.with_jacobian(x)
for i in range(2):
    d = np.zeros((1, 2)); d[0, i] = 1e-5
    assert np.allclose((net(x + d) - net(x - d)) / 2e-5, J[:, i], rtol=1e-5), "input derivative"
X, Y = dataset(w, 100, 4)
assert np.sqrt(np.mean((net(X) - Y)**2)) < 0.05, "network against new Monte Carlo data"
wl, p = np.arange(450, 801, 10.0), np.array([0.03, 0.7, 0.006, 3.0, 1.2])
assert np.allclose(invert(net, wl, forward(net, wl, p))[0], p, rtol=1e-3), "recovers its own spectrum"
print("PASS skin-reflectance-neural-inversion")
