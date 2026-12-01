"""Reduced-order (RO) channel: POD of stacked fields + GP regression on modal
coefficients, with Monte-Carlo propagation of coefficient uncertainty through
the quality functional. Baselines: POD-MLP ensemble, POD-RBF, direct QoI-GP."""
import numpy as np, time
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from sklearn.neural_network import MLPRegressor
from scipy.interpolate import RBFInterpolator
import hf_model as hm

SCALES = np.array([0.1, 0.05, 5.0])   # field scaling for h [mm], eps [-], sr [MPa]


def stack(h, e, sr):
    return np.concatenate([(h - 2.2) / SCALES[0], e / SCALES[1], sr / SCALES[2]], axis=1)


def unstack(Z):
    n = hm.N
    return Z[:, :n] * SCALES[0] + 2.2, Z[:, n:2 * n] * SCALES[1], Z[:, 2 * n:] * SCALES[2]


def xnorm(X):
    return (X - hm.XLO) / (hm.XHI - hm.XLO)


class POD:
    def __init__(self, energy=0.99999, rmax=40):
        self.energy, self.rmax = energy, rmax

    def fit(self, Z):
        self.mean = Z.mean(0)
        U, s, Vt = np.linalg.svd(Z - self.mean, full_matrices=False)
        self.sv = s
        cum = np.cumsum(s ** 2) / np.sum(s ** 2)
        self.r = min(int(np.searchsorted(cum, self.energy) + 1), self.rmax)
        self.V = Vt[:self.r].T
        return self

    def proj(self, Z):
        return (Z - self.mean) @ self.V

    def recon(self, A):
        return A @ self.V.T + self.mean


class PODGP:
    name = "POD-GP"

    def __init__(self, energy=0.99999, nmc=64, seed=0):
        self.pod = POD(energy); self.nmc = nmc; self.rng = np.random.default_rng(seed)

    def fit(self, X, h, e, sr, kernels=None):
        Z = stack(h, e, sr)
        self.pod.fit(Z)
        A = self.pod.proj(Z)
        self.asd = A.std(0)
        Xn = xnorm(X)
        self.gps = []
        for j in range(self.pod.r):
            if kernels is None:
                k = C(1.0) * Matern(length_scale=np.ones(X.shape[1]), length_scale_bounds=(1e-2, 1e2), nu=2.5) \
                    + WhiteKernel(1e-4, (1e-8, 1e-1))
                gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=1,
                                              random_state=j)
            else:
                gp = GaussianProcessRegressor(kernels[j], optimizer=None)
            gp.fit(Xn, A[:, j] / self.asd[j])
            self.gps.append(gp)
        self.kernels = [g.kernel_ for g in self.gps]
        h0, e0, s0 = unstack(self.pod.recon(A))
        self.trunc_sd = (hm.qoi(X, h0, e0, s0) - hm.qoi(X, h, e, sr)).std(0)
        return self

    def refit(self, X, h, e, sr):
        """Backfeeding: refit GPs on augmented data, hyper-parameters frozen, POD basis kept."""
        A = self.pod.proj(stack(h, e, sr)); Xn = xnorm(X)
        for j, gp in enumerate(self.gps):
            g = GaussianProcessRegressor(self.kernels[j], optimizer=None)
            g.fit(Xn, A[:, j] / self.asd[j]); self.gps[j] = g
        return self

    def coef(self, X):
        Xn = xnorm(np.atleast_2d(X))
        mu = np.zeros((len(Xn), self.pod.r)); sd = np.zeros_like(mu)
        for j, gp in enumerate(self.gps):
            m, s = gp.predict(Xn, return_std=True)
            mu[:, j] = m * self.asd[j]; sd[:, j] = s * self.asd[j]
        return mu, sd

    def predict_fields(self, X):
        mu, _ = self.coef(X)
        return unstack(self.pod.recon(mu))

    def predict_qoi(self, X):
        """Mean and std of QoIs by MC through the quality functional."""
        X = np.atleast_2d(X)
        mu, sd = self.coef(X)
        B, r = mu.shape
        eps = self.rng.standard_normal((self.nmc, B, r))
        A = mu[None] + eps * sd[None]
        h, e, sr = unstack(self.pod.recon(A.reshape(-1, r)))
        Xr = np.repeat(X[None], self.nmc, 0).reshape(-1, X.shape[1])
        Y = hm.qoi(Xr, h, e, sr).reshape(self.nmc, B, 3)
        h0, e0, s0 = unstack(self.pod.recon(mu))
        return hm.qoi(X, h0, e0, s0), np.sqrt(Y.var(0) + self.trunc_sd ** 2)


class PODMLP:
    name = "POD-MLP-Ens"

    def __init__(self, energy=0.99999, M=5):
        self.pod = POD(energy); self.M = M

    def fit(self, X, h, e, sr):
        Z = stack(h, e, sr); self.pod.fit(Z); A = self.pod.proj(Z)
        self.asd = A.std(0)
        self.nets = [MLPRegressor(hidden_layer_sizes=(128, 128), activation="tanh", alpha=1e-4, max_iter=4000,
                                  learning_rate_init=2e-3, random_state=m, tol=1e-7,
                                  n_iter_no_change=200).fit(xnorm(X), A / self.asd)
                     for m in range(self.M)]
        return self

    def predict_qoi(self, X):
        X = np.atleast_2d(X); Xn = xnorm(X)
        Ys = []
        for net in self.nets:
            h, e, sr = unstack(self.pod.recon(net.predict(Xn).reshape(len(X), -1) * self.asd))
            Ys.append(hm.qoi(X, h, e, sr))
        Ys = np.stack(Ys)
        return Ys.mean(0), Ys.std(0)

    def predict_fields(self, X):
        Xn = xnorm(np.atleast_2d(X))
        A = np.mean([n.predict(Xn).reshape(len(Xn), -1) for n in self.nets], 0) * self.asd
        return unstack(self.pod.recon(A))


class PODRBF:
    name = "POD-RBF"

    def __init__(self, energy=0.99999):
        self.pod = POD(energy)

    def fit(self, X, h, e, sr):
        Z = stack(h, e, sr); self.pod.fit(Z); A = self.pod.proj(Z)
        self.rbf = RBFInterpolator(xnorm(X), A, kernel="thin_plate_spline", smoothing=1e-6)
        return self

    def predict_fields(self, X):
        return unstack(self.pod.recon(self.rbf(xnorm(np.atleast_2d(X)))))

    def predict_qoi(self, X):
        X = np.atleast_2d(X); h, e, sr = self.predict_fields(X)
        Y = hm.qoi(X, h, e, sr)
        return Y, np.full_like(Y, np.nan)


class QoIGP:
    name = "Direct QoI-GP"

    def fit(self, X, h, e, sr):
        Y = hm.qoi(X, h, e, sr); self.m = Y.mean(0); self.s = Y.std(0)
        self.gps = []
        for k in range(3):
            ker = C(1.0) * Matern(length_scale=np.ones(X.shape[1]), length_scale_bounds=(1e-2, 1e2), nu=2.5) \
                + WhiteKernel(1e-4, (1e-8, 1e-1))
            self.gps.append(GaussianProcessRegressor(ker, n_restarts_optimizer=1, random_state=k)
                            .fit(xnorm(X), (Y[:, k] - self.m[k]) / self.s[k]))
        return self

    def predict_qoi(self, X):
        Xn = xnorm(np.atleast_2d(X)); mu = []; sd = []
        for k, gp in enumerate(self.gps):
            a, b = gp.predict(Xn, return_std=True)
            mu.append(a * self.s[k] + self.m[k]); sd.append(b * self.s[k])
        return np.stack(mu, 1), np.stack(sd, 1)
