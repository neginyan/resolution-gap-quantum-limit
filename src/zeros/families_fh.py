"""Stage FH state families at the cut, built from Bargmann terms (cutcore.term).
Squeezing gamma = g e^{i psi}: the Husimi function is elongated along the angle -psi/2 in the (z, p) plane
(gamma > 0: along z;  gamma = -i g: along v = (z+p)/sqrt2, i.e. squeezed along w;  gamma = +i g: along w)."""
import numpy as np
from math import factorial
import cutcore as C

EV = np.array([1.0, 1.0]) / np.sqrt(2)
EW = np.array([1.0, -1.0]) / np.sqrt(2)


def coh(hb, x, gamma=0.0, c=1.0):
    return C.term(c, [1.0], gamma, C.alpha_of(hb, *x))


CEN = (0.6, 0.25)          # generic centre (states at the origin are symmetric: R' = N = 0 there)


def fock_terms(hb, coeffs, centre=CEN, gamma=0.0):
    return [C.term(1.0, C.fock_coeffs_to_poly(np.asarray(coeffs, complex)), gamma, C.alpha_of(hb, *centre))]


def zeros_state(hb, zeros_phys, centre=None, gamma=0.0, name='', family='Z'):
    """Pure state whose Bargmann function is prod_k (alpha - a_k) e^{gamma alpha^2/2} around the centre:
    the zeros of its Husimi function are exactly the given phase-space points (if gamma = 0 they are its only zeros)."""
    if centre is None:
        centre = tuple(np.mean(np.array(zeros_phys), axis=0)) if zeros_phys else CEN
    a0 = C.alpha_of(hb, *centre)
    roots = [C.alpha_of(hb, *x) - a0 for x in zeros_phys]
    P = np.polynomial.polynomial.polyfromroots(roots) if roots else np.array([1.0])
    return C.pure(hb, [C.term(1.0, P, gamma, a0)], name, family)


def g_of_width(hb, var_long):
    """|gamma| giving Husimi variance var_long along the long axis (var_long = hbar/(1-|gamma|))."""
    return max(0.0, 1 - hb / var_long)


def family_nozero(hb):
    out = []
    out.append(C.mixed(hb, [(0.5, fock_terms(hb, [1])), (0.5, fock_terms(hb, [0, 1]))], 'mixed (|0><0|+|1><1|)/2', 'nozero'))
    x = 0.5
    ws = [(1 - x) * x ** n for n in range(9)]
    out.append(C.mixed(hb, [(w, fock_terms(hb, np.eye(9)[n])) for n, w in enumerate(ws)], 'thermal nbar=1', 'nozero'))
    out.append(C.pure(hb, [coh(hb, (0.3, 0.2))], 'coherent at (0.3,0.2)', 'nozero'))
    for g, lab in ((-0.8j, 'squeezed along w'), (0.8j, 'squeezed along v'), (0.8, 'elongated along z')):
        out.append(C.pure(hb, [coh(hb, CEN, g)], 'Gaussian ' + lab + ' |gamma|=0.8', 'nozero'))
    rng = np.random.default_rng(11)
    for i in range(2):
        cs = [rng.normal(size=5) + 1j * rng.normal(size=5) for _ in range(3)]
        ws = rng.dirichlet(np.ones(3))
        out.append(C.mixed(hb, [(w, fock_terms(hb, c / np.linalg.norm(c))) for w, c in zip(ws, cs)], 'random mixed rank 3 #%d' % i, 'nozero'))
    return out


def family_fock(hb):
    out = []
    for n in range(1, 6):
        out.append(C.pure(hb, fock_terms(hb, np.eye(n + 1)[n]), '|%d> (zero of order %d)' % (n, n), 'fock'))
    # generic (simple) zeros: superpositions |0> + |n>
    for n in range(1, 6):
        c = np.zeros(n + 1, complex); c[0] = 1; c[n] = 1
        out.append(C.pure(hb, fock_terms(hb, c / np.sqrt(2)), '(|0>+|%d>)/sqrt2 (%d simple zeros)' % (n, n), 'fock'))
    for n in (1, 3):
        out.append(C.pure(hb, fock_terms(hb, np.eye(n + 1)[n], gamma=-0.6j), '|%d> squeezed along w (gamma=-0.6i)' % n, 'fock'))
        out.append(C.pure(hb, fock_terms(hb, np.eye(n + 1)[n], centre=(0.9, -0.4)), '|%d> displaced to (0.9,-0.4)' % n, 'fock'))
    return out


def family_cat(hb):
    out = []
    sc = np.sqrt(hb / 2)
    for m in (1.5, 3.0, 5.0):
        for phi in (0.0, np.pi / 2, np.pi):
            d = m * sc
            t = [coh(hb, (CEN[0] + d, CEN[1])), coh(hb, (CEN[0] - d, CEN[1]), c=np.exp(1j * phi))]
            out.append(C.pure(hb, t, 'cat along z d=%.1f sqrt(hbar/2) phi=%.2f' % (m, phi), 'cat'))
    for e, lab in ((np.array([0.0, 1.0]), 'p'), (EW, 'w'), (EV, 'v')):
        d = 3 * sc
        t = [coh(hb, tuple(CEN + d * e)), coh(hb, tuple(CEN - d * e), c=1j)]
        out.append(C.pure(hb, t, 'cat along %s d=3 sqrt(hbar/2) phi=pi/2' % lab, 'cat'))
    # cats of squeezed parts (parts elongated across the separation: dense interference zeros)
    for e, g, lab in ((EW, -0.7j, 'w, parts squeezed along w'), (np.array([1.0, 0.0]), -0.7, 'z, parts squeezed along z')):
        d = 4 * sc
        t = [coh(hb, tuple(CEN + d * e), g), coh(hb, tuple(CEN - d * e), g, c=1j)]
        out.append(C.pure(hb, t, 'cat along ' + lab, 'cat'))
    return out


def family_comb(hb):
    """K Gaussians spaced along w by D = k0 hbar/sigma, elongated along w (as stage FE): the interference zeros sit
    between the parts; for large K most of them lie where the envelope is tiny (outside the observer's range)."""
    out = []
    sig = np.sqrt(hb / 2)
    for K in (2, 3, 5, 7):
        for k0 in (1.0, 2.0, 3.0):
            D = k0 * hb / sig
            width = 1.2 * D
            g = 1j * g_of_width(hb, width ** 2 + hb / 2)
            js = np.arange(K) - (K - 1) / 2
            amps = np.exp(-0.5 * (js / (0.6 * K)) ** 2)
            t = [coh(hb, tuple(CEN + j * D * EW), g, a) for j, a in zip(js, amps)]
            out.append(C.pure(hb, t, 'comb K=%d k0=%g' % (K, k0), 'comb'))
    return out


def family_random(hb, n=8, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        nmax = int(rng.integers(4, 9))
        c = rng.normal(size=nmax + 1) + 1j * rng.normal(size=nmax + 1)
        g = rng.uniform(0, 0.6) * np.exp(1j * rng.uniform(0, 2 * np.pi)) if i % 2 else 0.0
        out.append(C.pure(hb, fock_terms(hb, c / np.linalg.norm(c), gamma=g), 'random pure #%d (nmax=%d, |gamma|=%.2f)' % (i, nmax, abs(g)), 'random'))
    return out


def family_zeros(hb):
    """Prescribed zero configurations (the zeros are put where the observer looks, |z| <~ 1)."""
    out = []
    s = np.sqrt(hb / 2)
    out.append(zeros_state(hb, [(0.6, 0.25)], name='1 zero at (0.6,0.25)'))
    for m in (2, 3, 5):
        for dsp in (1.0, 2.0, 4.0):
            pts = [(CEN[0] + (j - (m - 1) / 2) * dsp * s, CEN[1]) for j in range(m)]
            out.append(zeros_state(hb, pts, name='%d zeros in a row along z, spacing %.0f sigma' % (m, dsp)))
            pts = [(CEN[0], CEN[1] + (j - (m - 1) / 2) * dsp * s) for j in range(m)]
            out.append(zeros_state(hb, pts, name='%d zeros in a row along p, spacing %.0f sigma' % (m, dsp)))
    out.append(zeros_state(hb, [(CEN[0] + s * np.cos(t), CEN[1] + s * np.sin(t)) for t in 2 * np.pi * np.arange(5) / 5], name='5 zeros on a ring of radius sigma'))
    out.append(zeros_state(hb, [(0.6 + 0.5 * s, 0.25), (0.6 - 0.5 * s, 0.25)], name='close pair at (0.6,0.25) (distance sigma)'))
    return out


def all_families(hb):
    return family_nozero(hb) + family_fock(hb) + family_cat(hb) + family_comb(hb) + family_random(hb) + family_zeros(hb)
