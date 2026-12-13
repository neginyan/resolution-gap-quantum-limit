"""Stage FI: the zero strength of a pure state at the cut, in alpha-units (independent of hbar):
    4 pi Z = sum_k e^{-|a_k|^2} |h'(a_k)|^2 / ||h||^2,   ||h||^2 = int |h|^2 e^{-|alpha|^2} d^2 alpha / pi,
for h(alpha) = prod_k (alpha - a_k) * exp(gamma alpha^2 / 2)   (gamma real, 0 <= gamma < 1; a rotation makes this general).
Also the zero-counting functional  E_q[ sum_k ln^+(R / |beta - a_k|) ]  (Jensen-KL lemma: <= R^2/2)."""
import numpy as np
from scipy.special import gammaln, logsumexp


def log_norm_coeff(zeros):
    """ln ||h||^2 from the polynomial coefficients (gamma = 0): sum |c_n|^2 n!."""
    c = np.poly(np.asarray(zeros, complex))[::-1]              # low to high
    n = np.arange(len(c))
    with np.errstate(divide='ignore'):
        return float(logsumexp(2 * np.log(np.abs(c)) + gammaln(n + 1)))


def log_norm_gh(zeros, gamma=0.0, extra=10):
    """ln ||h||^2 by tensor Gauss-Hermite quadrature (exact for polynomial x Gaussian); gamma real in [0, 1)."""
    zeros = np.asarray(zeros, complex)
    n = len(zeros) + extra
    x, w = np.polynomial.hermite.hermgauss(n)
    X, Y = np.meshgrid(x / np.sqrt(1 - gamma), x / np.sqrt(1 + gamma), indexing='ij')
    W = np.outer(w, w) / np.sqrt(1 - gamma * gamma) / np.pi
    al = X + 1j * Y
    lg = np.zeros(al.shape)
    for a in zeros:
        lg += 2 * np.log(np.abs(al - a) + 1e-300)
    return float(logsumexp(lg + np.log(W)))


def log_norm_grid(zeros, gamma=0.0, n=700, pad=5.0):
    """ln ||h||^2 by a plain grid sum (for many zeros)."""
    zeros = np.asarray(zeros, complex)
    R = (np.max(np.abs(zeros)) if len(zeros) else 0.0) + pad / np.sqrt(1 - gamma)
    x = np.linspace(-R, R, n)
    X, Y = np.meshgrid(x, x, indexing='ij')
    al = X + 1j * Y
    lg = -(1 - gamma) * X ** 2 - (1 + gamma) * Y ** 2
    for a in zeros:
        lg = lg + 2 * np.log(np.abs(al - a) + 1e-300)
    return float(logsumexp(lg) + 2 * np.log(x[1] - x[0]) - np.log(np.pi)), (X, Y, lg)


def log_terms(zeros, gamma=0.0):
    """ln( e^{-|a_k|^2} |h'(a_k)|^2 ) for each zero."""
    zeros = np.asarray(zeros, complex)
    d = np.abs(zeros[:, None] - zeros[None, :])
    np.fill_diagonal(d, 1.0)
    return -np.abs(zeros) ** 2 + gamma * np.real(zeros ** 2) + 2 * np.sum(np.log(d + 1e-300), axis=1)


def four_pi_Z(zeros, gamma=0.0, norm='auto'):
    zeros = np.asarray(zeros, complex)
    if norm == 'auto':
        norm = 'coeff' if (gamma == 0 and len(zeros) <= 30) else ('gh' if len(zeros) <= 60 else 'grid')
    if norm == 'coeff':
        ln = log_norm_coeff(zeros)
    elif norm == 'gh':
        ln = log_norm_gh(zeros, gamma)
    else:
        ln = log_norm_grid(zeros, gamma)[0]
    return float(np.exp(logsumexp(log_terms(zeros, gamma)) - ln))


def zero_count(zeros, R, gamma=0.0, n=900, pad=5.0):
    """E_q[ sum_k ln^+(R/|beta - a_k|) ] by a grid sum; the Jensen-KL lemma says <= R^2/2."""
    zeros = np.asarray(zeros, complex)
    ln, (X, Y, lg) = log_norm_grid(zeros, gamma, n=n, pad=pad)
    q = np.exp(lg - ln) / np.pi                      # Husimi density in alpha-units (integrates to 1)
    al = X + 1j * Y
    s = np.zeros(al.shape)
    for a in zeros:
        r = np.abs(al - a)
        s += np.where(r < R, np.log(R / np.maximum(r, 1e-300)), 0.0)
    h2 = (X[1, 0] - X[0, 0]) ** 2
    return float(np.sum(q * s) * h2), float(np.sum(q) * h2)


def lattice(kind, spacing, L, shift=0j):
    """Lattice points within radius L: 'sq' (square) or 'hex' (triangular), nearest-neighbour distance = spacing."""
    m = int(np.ceil(L / spacing)) + 2
    pts = []
    for i in range(-m, m + 1):
        for j in range(-m, m + 1):
            p = spacing * (i + 1j * j) if kind == 'sq' else spacing * (i + j * np.exp(1j * np.pi / 3))
            p = p + shift
            if abs(p) <= L:
                pts.append(p)
    return np.array(pts)
