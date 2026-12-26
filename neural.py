"""Small neural network with exact derivatives (NumPy), trained with L-BFGS."""
import numpy as np
from scipy.optimize import minimize


class Network:
    """Two tanh hidden layers. Inputs and outputs are standardised internally."""

    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.sizes = sizes
        self.W = [rng.normal(0, 1 / np.sqrt(a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.B = [np.zeros(b) for b in sizes[1:]]
        self.xm, self.xs, self.ym, self.ys = 0.0, 1.0, 0.0, 1.0

    def _pack(self):
        return np.concatenate([v.ravel() for v in self.W + self.B])

    def _unpack(self, t):
        i = 0
        for group in (self.W, self.B):
            for k, v in enumerate(group):
                group[k] = t[i:i + v.size].reshape(v.shape)
                i += v.size

    def fit(self, X, Y, iterations=1500, weight_decay=1e-7):
        """Least-squares training on rows of X (inputs) and Y (outputs). Returns the rms error."""
        self.xm, self.xs, self.ym, self.ys = X.mean(0), X.std(0), Y.mean(0), Y.std(0)
        x, y = (X - self.xm) / self.xs, (Y - self.ym) / self.ys

        def loss(t):
            self._unpack(t)
            a = [x]
            for W, b in zip(self.W[:-1], self.B[:-1]):
                a.append(np.tanh(a[-1] @ W + b))
            e = (a[-1] @ self.W[-1] + self.B[-1] - y) / y.size
            f = 0.5 * y.size * (e**2).sum() + 0.5 * weight_decay * (t**2).sum()
            gW, gB = [], []
            for k in range(len(self.W) - 1, -1, -1):
                gW.insert(0, a[k].T @ e); gB.insert(0, e.sum(0))
                e = (e @ self.W[k].T) * (1 - a[k]**2)
            return f, np.concatenate([v.ravel() for v in gW + gB]) + weight_decay * t

        r = minimize(loss, self._pack(), jac=True, method="L-BFGS-B", options=dict(maxiter=iterations, maxfun=2 * iterations, maxcor=30))
        self._unpack(r.x)
        return float(np.sqrt(np.mean((self(X) - Y)**2)))

    def __call__(self, X):
        """Network output for rows of X."""
        return self.with_jacobian(X, False)

    def with_jacobian(self, X, jacobian=True):
        """Output, and its derivative d(output j)/d(input i) with shape (rows, i, j)."""
        a = (np.atleast_2d(X) - self.xm) / self.xs
        J = np.broadcast_to(np.diag(1 / self.xs), (len(a),) + (self.sizes[0],) * 2) if jacobian else None
        for k, (W, b) in enumerate(zip(self.W, self.B)):
            a = a @ W + b
            if jacobian:
                J = J @ W
            if k < len(self.W) - 1:
                a = np.tanh(a)
                if jacobian:
                    J = J * (1 - a**2)[:, None, :]
        y = a * self.ys + self.ym
        return (y, J * self.ys) if jacobian else y

    def save(self, path):
        """Write weights and scaling to a .npz file."""
        np.savez(path, sizes=self.sizes, t=self._pack(), xm=self.xm, xs=self.xs, ym=self.ym, ys=self.ys)

    @classmethod
    def load(cls, path):
        """Read a network written by save."""
        d = np.load(path)
        o = cls([int(v) for v in d["sizes"]])
        o._unpack(d["t"])
        o.xm, o.xs, o.ym, o.ys = d["xm"], d["xs"], d["ym"], d["ys"]
        return o
