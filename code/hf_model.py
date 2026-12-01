"""High-fidelity (HF) axisymmetric incremental model of multi-pass spinning of a
poly-V pulley wall, plus the quality functional and the 'plant' (ground truth).

State on the generatrix grid s_j (j=0..N-1):  wall thickness h, equivalent
plastic strain eps.  Each pass p sweeps the roller contact zone along s; the
thickness obeys an implicit diffusion-reaction equation

  dh/dtau = d/ds( D(eps) dh/ds ) - beta_p(eps) g_p(s,tau) (h - h*_p)_+

solved with a backward-Euler step, one Picard correction of the flow stress
and a batched Thomas algorithm (so many parts can be evaluated at once).
"""
import numpy as np

N = 240               # grid nodes
L = 60.0              # generatrix length [mm]
S = np.linspace(0.0, L, N)
DS = S[1] - S[0]
P = 4                 # passes
K_STEPS = 150         # pseudo-time steps per pass
SIG_REF = 520.0       # MPa
F0, N0 = 0.7, 600.0
GROOVE = (30.0, 54.0) # groove zone [mm]
PITCH = 3.56          # PK profile pitch [mm]
A_P = np.array([0.30, 0.30, 0.55, 0.65])   # pass reduction gains
LSL_H, LSL_PHI, USL_U = 2.030, 0.962, 10.6  # specification limits

# input names (recorded by MES/SAP/PLM; known to the twin)
XNAMES = ["f", "n", "r", "c", "t0", "K", "nh", "mu", "T", "w",
          "k1", "k2", "k3", "k4", "d3", "d4"]
XLO = np.array([0.30, 300., 4.0, 0.88, 2.40, 480., 0.18, 0.05, 15., 0.0,
                0.70, 0.70, 0.70, 0.70, -0.03, -0.03])
XHI = np.array([1.20, 900., 10.0, 1.02, 2.60, 560., 0.26, 0.15, 45., 1.0,
                1.30, 1.30, 1.30, 1.30, 0.03, 0.03])

zone = ((S >= GROOVE[0]) & (S <= GROOVE[1])).astype(float)
# smooth zone indicator
_ker = np.exp(-0.5 * (np.arange(-12, 13) * DS / 1.0) ** 2); _ker /= _ker.sum()
zone_s = np.convolve(zone, _ker, mode="same")
vprof = 0.5 * (1 + np.cos(2 * np.pi * (S - GROOVE[0]) / PITCH))
PSI = np.stack([np.full(N, 0.55) * (0.6 + 0.4 * S / L),           # pass1 preform
                np.full(N, 0.55) * (0.6 + 0.4 * S / L),           # pass2 preform
                0.25 + 0.75 * zone_s * (0.4 + 0.6 * vprof),       # pass3 groove
                0.20 + 0.80 * zone_s * vprof])                    # pass4 finish


def _thomas(a, b, c, d):
    """Batched tridiagonal solve. a,b,c,d: (B,N); a[:,0], c[:,-1] unused."""
    B, n = b.shape
    cp = np.empty_like(b); dp = np.empty_like(b)
    cp[:, 0] = c[:, 0] / b[:, 0]; dp[:, 0] = d[:, 0] / b[:, 0]
    for j in range(1, n):
        m = b[:, j] - a[:, j] * cp[:, j - 1]
        cp[:, j] = c[:, j] / m
        dp[:, j] = (d[:, j] - a[:, j] * dp[:, j - 1]) / m
    x = np.empty_like(b)
    x[:, -1] = dp[:, -1]
    for j in range(n - 2, -1, -1):
        x[:, j] = dp[:, j] - cp[:, j] * x[:, j + 1]
    return x


def hf_solve(X, wear_gain=None, picard=2, return_history=False):
    """X: (B,10) physical inputs. wear_gain: (B,) multiplier of wear effect
    (1 in the twin; hidden value in the plant). Returns fields h, eps (B,N)."""
    X = np.atleast_2d(X).astype(float)
    B = X.shape[0]
    f, n, r, c, t0, K, nh, mu, T, w = X[:, :10].T
    kp = X[:, 10:14]; dp = np.zeros((B, 4)); dp[:, 2:] = X[:, 14:16]
    wg = np.ones(B) if wear_gain is None else np.asarray(wear_gain, float)
    r_eff = r * (1 + 0.15 * wg * w)
    mu_eff = mu + 0.05 * wg * w
    therm0 = 1 - 0.0015 * (T - 20.0)
    therm = 1 - 0.0015 * (T - 20.0)
    h = np.repeat(t0[:, None], N, axis=1)
    eps = np.zeros((B, N))
    dtau = 1.0 / K_STEPS
    hist = []
    for p in range(P):
        fp = f * kp[:, p]
        ell = 0.9 * np.sqrt(r_eff * fp)                 # contact half-width
        lam = (fp / F0) ** 0.6 * (n / N0) ** -0.15 * (1 + 2.0 * mu_eff)
        pc = 430.0 * (fp / F0) ** 0.35 * (1 + mu_eff) * (r_eff / 7.0) ** -0.25  # contact pressure
        delta = A_P[p] * (1.10 - (c + dp[:, p]))        # target reduction
        hstar = h * (1 - delta[:, None] * PSI[p][None, :])
        for k in range(K_STEPS):
            sr = L * (k + 0.5) / K_STEPS if p % 2 == 0 else L * (1 - (k + 0.5) / K_STEPS)
            g = np.exp(-0.5 * ((S[None, :] - sr) / ell[:, None]) ** 2)
            h_old = h
            eps_it = eps
            for it in range(picard):
                sig = K[:, None] * (0.01 + eps_it) ** nh[:, None] * therm[:, None]
                ratio = SIG_REF / sig
                drive = (pc[:, None] - sig) / 25.0          # yield-threshold contact law
                act_y = np.where(drive > 30, drive, np.log1p(np.exp(np.minimum(drive, 30))))
                beta = 3.0 * lam[:, None] * ratio ** 0.8 * act_y
                D = 0.6 * (fp / F0)[:, None] * ratio * g + 0.02
                act = (h_old > hstar).astype(float)
                R = beta * g * act
                # implicit: (1 + dtau R) h - dtau d/ds(D dh/ds) = h_old + dtau R hstar
                Dp = 0.5 * (D[:, 1:] + D[:, :-1]) / DS ** 2
                a = np.zeros((B, N)); cc = np.zeros((B, N))
                a[:, 1:] = -dtau * Dp
                cc[:, :-1] = -dtau * Dp
                bdiag = 1 + dtau * R
                bdiag[:, 1:] += dtau * Dp
                bdiag[:, :-1] += dtau * Dp
                h_new = _thomas(a, bdiag, cc, h_old + dtau * R * hstar)
                deps = (2 / np.sqrt(3)) * np.maximum(0.0, np.log(h_old / h_new)) \
                    + 0.04 * dtau * g * (fp / F0)[:, None] * (1 + mu_eff)[:, None]
                eps_it = eps + deps
            h, eps = h_new, eps_it
        if p == 0:
            # flange wrinkling onset (first pass): sharp instability criterion
            Wc = (fp / F0) * (1.0 / (h.min(axis=1) / 2.3) ** 2) * (n / N0) ** -0.2 * (1 - 1.5 * (c - 0.95))
            amp = 0.06 * np.log1p(np.exp((Wc - 1.9) / 0.03)) * 0.03 / 0.06
            wr = amp[:, None] * np.sin(2 * np.pi * S / 6.0)[None, :] * np.exp(-S / 18.0)[None, :]
            h = h + wr
            eps = eps + 3.0 * np.abs(wr)
        if return_history:
            hist.append((h.copy(), eps.copy()))
    if return_history:
        return h, eps, hist
    return h, eps


def gsmooth(x, sd=2.0):
    k = np.exp(-0.5 * (np.arange(-15, 16) * DS / sd) ** 2); k /= k.sum()
    xp = np.pad(x, ((0, 0), (15, 15)), mode="edge")
    out = np.stack([np.convolve(row, k, mode="valid") for row in xp])
    return out


def residual_stress(X, h, eps):
    K, nh, T = X[:, 5], X[:, 6], X[:, 8]
    sig = K[:, None] * (0.01 + eps) ** nh[:, None] * (1 - 0.0015 * (T[:, None] - 20))
    sr = 0.9 * sig * (eps - gsmooth(eps, 2.0))
    return sr - sr.mean(axis=1, keepdims=True)


def fields(X, wear_gain=None):
    X = np.atleast_2d(X)
    h, eps = hf_solve(X, wear_gain)
    sr = residual_stress(X, h, eps)
    return h, eps, sr


def qoi(X, h, eps, sr, extra_U=None):
    """Quality functional: min wall [mm], wedge filling ratio [-], imbalance [g mm]."""
    X = np.atleast_2d(X)
    K, nh, T = X[:, 5], X[:, 6], X[:, 8]
    hmin = h.min(axis=1)
    zi = zone > 0
    sig_mean = (K[:, None] * (0.01 + eps[:, zi]) ** nh[:, None]).mean(axis=1) * (1 - 0.0015 * (T - 20))
    em = eps[:, zi].mean(axis=1)
    z = em * (SIG_REF / sig_mean) ** 0.7
    phi = 0.80 + 0.19 * (1 - np.exp(-z / 0.10))
    rough = np.sqrt(np.mean(np.diff(h[:, zi], axis=1) ** 2, axis=1)) / DS
    srr = np.sqrt(np.mean(sr ** 2, axis=1))
    flange = S < 18.0
    wav = np.sqrt(np.mean(np.diff(h[:, flange], axis=1) ** 2, axis=1)) / DS
    U = 3.0 + 60.0 * rough + 0.045 * srr + 90.0 * wav
    if extra_U is not None:
        U = np.sqrt(U ** 2 + extra_U ** 2)
    return np.stack([hmin, phi, U], axis=1)


def conform(Y):
    return (Y[:, 0] >= LSL_H) & (Y[:, 1] >= LSL_PHI) & (Y[:, 2] <= USL_U)


def sample_inputs(n, rng, lo=XLO, hi=XHI):
    from scipy.stats import qmc
    u = qmc.Sobol(d=len(lo), scramble=True, seed=rng.integers(1 << 31)).random(n)
    return lo + u * (hi - lo)
