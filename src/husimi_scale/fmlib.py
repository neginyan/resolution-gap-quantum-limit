"""Stage FM: float versions of the functions of the report (the certified versions are in fm_constants.py) and grid helpers.

 S_j(X) = sum_n (-1)^n X^{j+n+1} / (n! (j+n+1)^2) = 4 I_j(R), X = R^2          (theorem Z:  sum_j S_j Z_j/(j!)^2 <= X)
 Theorem Z':  S_0(X)(1 - J) + S_1(X) Z_1 <= X   for every X > 0, hence
              zeta := Z_1 - 1 <= psi(J) := min_X [X - S_0(X)(1 - J)]/S_1(X) - 1     (~ (4 sqrt2/3) sqrt J for small J)
 Relative bounds (q > 0):  X_V + E[V|G|^2] = zeta + 2J,   x_V := psi + 2J,  x_2 := min(2, psi + 3J)
     y_30 = y_03 = sqrt(6J),   y_21 = sigma sqrt(J x_2) + sqrt(x_V x_2) + 2J,   y_12 = sigma(2 sqrt J + sqrt(x_V J) + sigma J) + 5J + psi
 Theorem R:  |sigma J g_Q - Gamma| <= sigma Xi sqrt(S_p) + sigma^2 [5J/12 + r_3 + R_4],  Xi = sqrt(x_2)/3 + sqrt(x_V)/4,
     r_3 = U_3/8 + K_3/16,  U_3 = sum y_jl/(j! l!),  K_3 = sum k_jl y_jl/(j! l!)
 Inside:  b = [(x/sqrt2 + rho) + sqrt((x/sqrt2 + rho)^2 + 2 x^2)]/2,  x = Xi/sqrt(alpha),  rho = (5J/12 + r_3 + R_4)/alpha."""
import numpy as np
from math import factorial, sqrt, log, pi
from fractions import Fraction as Fr
from scipy import optimize


def S(j, X):
    tot, n = 0.0, 0
    while True:
        term = (-1) ** n * X ** (j + n + 1) / (factorial(n) * (j + n + 1) ** 2)
        tot += term
        if abs(term) < 1e-18 * max(abs(tot), 1e-300) and n > X:
            return tot
        n += 1


def T(X):
    """X - S_0(X) - S_1(X) = sum_{m>=3} (-1)^{m+1} (m-2) X^m / (m^2 (m-1)!)   (= sum_{j>=2} S_j(X)/j! > 0; no cancellation for small X)"""
    tot, mm = 0.0, 3
    while True:
        term = (-1) ** (mm + 1) * (mm - 2) * X ** mm / (mm * mm * factorial(mm - 1))
        tot += term
        if abs(term) < 1e-18 * max(abs(tot), 1e-300) and mm > X + 2:
            return tot
        mm += 1


def psiX(J, X):
    """[X - S_0(X)(1 - J)]/S_1(X) - 1 = [T(X) + J S_0(X)]/S_1(X)"""
    return (T(X) + J * S(0, X)) / S(1, X)


def psi(J):
    """min over X of psiX; the minimizer is ~ sqrt(18 J) for small J and 3.4785 for J = 1"""
    f = lambda lx: psiX(J, np.exp(lx))
    lx0 = np.log(min(sqrt(18 * J), 3.5))
    r = optimize.minimize_scalar(f, bounds=(lx0 - 2.5, min(lx0 + 2.5, np.log(8.0))), method='bounded', options=dict(xatol=1e-10))
    return min(r.fun, f(lx0))


def kfloat(j, l, sig):
    """k_jl >= int_0^1 |e^{-t^2 u^2} P_jl(u) - 2| du  (float, by quadrature of the exact integrand plus nothing)"""
    from scipy import integrate
    t = sig / 2
    P = lambda u: (1 + u) ** j * (1 - u) ** l + (1 - u) ** j * (1 + u) ** l
    return integrate.quad(lambda u: abs(np.exp(-t * t * u * u) * P(u) - 2), 0, 1, limit=200)[0]


_R4 = {}


def R4(sig):
    """n >= 4 part of theorem D's remainder / sigma^2 (absolute bound, FI's interval code; upper bound for all sigma' <= sig)"""
    key = Fr(repr(float(sig)))                       # the decimal value of sigma, exactly
    assert key <= Fr(1, 10), 'theorem D (FI) is stated for sigma <= 1/10'
    if key not in _R4:
        import fi_constants as fc
        C3, Zb, u, detail, tail = fc.constants(key, False, verbose=True)
        _R4[key] = float(sum(float(d[3].hi) for d in detail if d[0] >= 4) + float(tail.hi))
    return _R4[key]


def rel(J, sig, zeta=None):
    """the relative bounds; zeta = Z_1 - 1 may be supplied (the true value), otherwise psi(J) is used"""
    z = psi(J) if zeta is None else zeta
    xV = z + 2 * J
    x2 = min(2.0, z + 3 * J)
    y30 = sqrt(6 * J)
    y21 = sig * sqrt(J * x2) + sqrt(xV * x2) + 2 * J
    y12 = sig * (2 * sqrt(J) + sqrt(xV * J) + sig * J) + 5 * J + z
    U3 = 2 * y30 / 6 + (y21 + y12) / 2
    k30, k21 = kfloat(3, 0, sig), kfloat(2, 1, sig)
    K3 = 2 * k30 * y30 / 6 + k21 * (y21 + y12) / 2
    Xi = sqrt(x2) / 3 + sqrt(xV) / 4
    return dict(zeta=z, xV=xV, x2=x2, y30=y30, y21=y21, y12=y12, U3=U3, K3=K3, r3=U3 / 8 + K3 / 16, Xi=Xi)


def thmR(J, sig, Sp, zeta=None):
    r = rel(J, sig, zeta)
    return sig * r['Xi'] * sqrt(Sp) + sig ** 2 * (5 * J / 12 + r['r3'] + R4(sig))


def b_inside(J0, sig, R4val=None):
    """the inside bracket for all J <= J0, sigma' <= sig, (H2)"""
    al = 1 / (2 * (pi ** 2 + sig ** 2))
    r = rel(J0, sig)
    x = r['Xi'] / sqrt(al)
    rho = (5 * J0 / 12 + r['r3'] + (R4(sig) if R4val is None else R4val)) / al
    a = x / sqrt(2) + rho
    return (a + sqrt(a * a + 2 * x * x)) / 2, x, rho


def fO(gam, cO=0.97366, CD=1.4783):
    return 1 - 2 * cO / sqrt(gam) - (0.25 + CD) / gam


def J0(sig, gam, ca=0.0195, Ca=3.45):
    return gam * sig * sqrt(log(1 / sig) + Ca) / ca


# ------------------------------------------------------------------------------------------------ grid helpers
def Bs(bx, q):
    """B_jl from the Husimi density q by spectral derivatives:  B_jl = sum_k k! C(j,k) C(l,k) d^{j-k} dbar^{l-k} q"""
    D = lambda a, b: bx.dd(q, a, b)
    B = {(0, 0): q.astype(complex)}
    B[(1, 0)] = D(1, 0); B[(0, 1)] = np.conj(B[(1, 0)])
    B[(1, 1)] = D(1, 1) + q
    B[(2, 0)] = D(2, 0); B[(0, 2)] = np.conj(B[(2, 0)])
    B[(2, 1)] = D(2, 1) + 2 * B[(1, 0)]; B[(1, 2)] = np.conj(B[(2, 1)])
    B[(3, 0)] = D(3, 0); B[(0, 3)] = np.conj(B[(3, 0)])
    B[(2, 2)] = D(2, 2) + 4 * D(1, 1) + 2 * q
    return B


def log_formulas(bx, q, B=None):
    """J = int (q - B_11) ln q,   zeta = Z_1 - 1 = int (B_22 - 3 B_11 + q) ln q    (valid for every state, zeros included)"""
    B = Bs(bx, q) if B is None else B
    lq = np.log(np.maximum(q, 1e-300))
    J = bx.I((q - B[(1, 1)].real) * lq)
    zeta = bx.I((B[(2, 2)].real - 3 * B[(1, 1)].real + q) * lq)
    return J, zeta
