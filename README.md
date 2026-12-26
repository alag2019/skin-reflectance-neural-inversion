# Neural network inversion of skin reflectance

Recover blood, oxygenation, melanin and scattering from reflectance measured at several distances, using a network trained on Monte Carlo data.

![Output of the example](example.png)

## Background

Monte Carlo simulation is accurate but slow. Here photons are traced only once, without absorption; every other tissue follows by rescaling lengths and weighting paths with exp(-mua L). A small neural network learns the result. Because the network gives exact derivatives, the composition of the skin is found from a measured spectrum in a fraction of a second.

## Requirements

Python 3.9 or newer with NumPy (tested with Python 3.12.10, NumPy 2.5.5 and SciPy 1.18.1). Matplotlib is needed only for the figure.

SciPy is needed as well.

## How to run

1. Download this repository and open a terminal in it.
2. Type:

```
pip install numpy scipy matplotlib
python test_tool.py      # checks the installation, prints PASS
python run_example.py    # runs the example and draws the figure
```

## Files

| File | Content |
|---|---|
| `drs_mc.py` | Monte Carlo reflectance versus source-detector distance, for all optical properties at once. |
| `neural.py` | Small neural network with exact derivatives (NumPy), trained with L-BFGS. |
| `physiology.py` | Skin composition from spatially resolved reflectance spectra, through the trained network. |
| `train.py` | Make the Monte Carlo training set and train the network. |
| `run_example.py` | Example that draws the figure above |
| `test_tool.py` | Checks; prints PASS |
| `haemoglobin.csv` | Absorption of blood and water (published table) |
| `network.npz` | Trained network |

## Functions: inputs and outputs

```text
white_mc(photons=100000, g=0.8, n=1.4, seed=0, l_max=150.0, r_max=40.0)
    Trace photons once in a non-absorbing half space with reduced scattering 1.

    Returns exit distance r and path length L in units of 1/mus'. Because lengths scale with
    1/mus' and absorption is a factor exp(-mua*L), this single run serves every tissue.

reflectance(w, mua, musp, edges)
    Reflectance per area (1/mm^2) in the rings `edges` (mm) for mua, musp in 1/mm.

class Network
    Two tanh hidden layers. Inputs and outputs are standardised internally.

    Network.fit(self, X, Y, iterations=1500, weight_decay=1e-07)
        Least-squares training on rows of X (inputs) and Y (outputs). Returns the rms error.

    Network.with_jacobian(self, X, jacobian=True)
        Output, and its derivative d(output j)/d(input i) with shape (rows, i, j).

    Network.save(self, path)
        Write weights and scaling to a .npz file.

    Network.load(cls, path)
        Read a network written by save.

optics(wl, p, jacobian=False)
    mua and mus' (1/mm) at wl (nm) for p = NAMES; optionally their derivatives to p.

forward(net, wl, p)
    log reflectance, rows = wavelength, columns = source-detector distance.

invert(net, wl, log_r, starts=4, seed=0)
    Best composition for measured log reflectance; exact gradients through the network.

    Returns the parameters (order NAMES) and their standard errors.
```

## Checks

`test_tool.py` checks: Total reflectance against a published value (Giovanelli 1955); network derivatives against finite differences; network against fresh Monte Carlo photons; recovery of a known composition.

## Limits

One uniform layer, n = 1.4 and g = 0.8, absorption 0.004-2 /mm and reduced scattering 0.6-7 /mm. Run `train.py` again (about 20 s) for other detector distances. `haemoglobin.csv` holds the published absorption table of whole blood and water compiled by S. Prahl and S. L. Jacques (omlc.org); please keep this credit.

## Origin

- Author: G. Alagappan
- Original codes: 2026-02-24 to 2026-10-08
- Rewritten, documented and tested as a stand-alone tool in December 2026.

## Authors and dates

Author: G. Alagappan. Original codes 2026-02-24 to 2026-10-08; rewritten or packaged in December 2026.

## Please cite

No paper was found that describes exactly this code. If you use it, please cite this repository and, where it fits, the related work:

- Z. Y. Xu, S. A. Low, R. Anjana, M. Olivo, and G. Alagappan, "In-silico models of Skin – A Review", Nature Computational Science (to be submitted).

## Licence

No licence has been chosen yet. Please ask the author before you reuse or redistribute this code.
