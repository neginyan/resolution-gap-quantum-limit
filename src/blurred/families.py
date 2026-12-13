"""families.py -- the state families (A)-(E) of the search plan.

A State carries an analytic Wigner function (evaluated at physical points), its natural symplectic frame M (in which
its Wigner function is round on the scale sqrt(hbar)), and the sizes needed to choose a grid.  auto_grid() builds a
frame grid that contains the blurred density and resolves the finest structure of W.  Sizes are given in terms of
hbar and sigma, so the same family can be run at any (hbar, sigma).
"""
import numpy as np
import qgap as Q

SQ2 = np.sqrt(2.0)
QM = np.array([[1, 1], [1, -1]]) / SQ2          # columns: v, w directions in (z, p)
EV, EW = QM[:, 0], QM[:, 1]


def frame_vw(r):
    """Symplectic map that squeezes v by e^{-r} and stretches w by e^{r}; frame axis 1 -> v, frame axis 2 -> -w,
    so the blur is diagonal in frame coordinates and each frame axis gets its own resolution."""
    U = np.array([[1.0, -1.0], [1.0, 1.0]]) / SQ2
    return U @ np.diag([np.exp(-r), np.exp(r)])


class State:
    def __init__(self, name, Wfun, M, centres, cov_frame, fine, pure, gs=None, family=''):
        self.name, self.Wfun, self.M, self.pure, self.gs = name, Wfun, np.asarray(M, float), pure, gs
        self.centres = np.atleast_2d(np.asarray(centres, float))     # physical centres of the parts
        self.cov_frame = np.asarray(cov_frame, float)                 # largest covariance of a part, in frame coords
        self.fine = fine                                              # finest length of W in frame coords
        self.family = family or name[0]

    def W(self, grid):
        W = self.Wfun(grid.Z, grid.P)
        return W / grid.integ(W)


def auto_grid(st, hb, sig, n_max=2048, pts=3.5, nsig=7.0, zpts=2.0):
    """Frame grid with its own size and resolution along each frame axis.
    Non-Gaussian pure states have Husimi zeros; just above the cut varrho = Q * N(sigma~^2) has structure of
    physical size sigma~ = sqrt(sigma^2 - hbar/2) around them, so the grid also resolves sigma~ (zpts points)."""
    Mi = np.linalg.inv(st.M)
    cf = Mi @ st.centres.T                                            # frame centres
    blur = sig ** 2 * Mi @ Mi.T                                       # blur covariance in frame coords
    tot = st.cov_frame + blur
    L = [np.abs(cf[i]).max() + nsig * np.sqrt(tot[i, i]) for i in (0, 1)]
    ns = []
    for i in (0, 1):
        d = min(st.fine, np.sqrt(tot[i, i]), np.sqrt(np.linalg.eigvalsh(tot).min()) * np.sqrt(tot[i, i] / tot.diagonal().min())) / pts
        st2 = sig ** 2 - hb / 2
        if st.family != 'A':          # non-Gaussian: near-zero valleys of varrho have the blur's own width
            d = min(d, np.sqrt(sig ** 2 * (Mi @ Mi.T)[i, i]) / pts)
            if st2 > 0 and zpts > 0:
                d = min(d, np.sqrt(st2 * (Mi @ Mi.T)[i, i]) / zpts)
        n = int(np.ceil(2 * L[i] / d / 16.0)) * 16
        ns.append(max(64, min(n, n_max)))
    return Q.Grid(tuple(ns), L[0], L[1], M=st.M)


# --- constructors ---------------------------------------------------------------------------
def _gs_state(name, hb, comps_phys, C_phys, M, pure=True, family=''):
    gs = Q.GaussSum(hb, comps_phys)
    Mi = np.linalg.inv(M)
    Cf = Mi @ C_phys @ Mi.T
    cen = np.array([[c[2], c[3]] for c in comps_phys])
    fine = np.sqrt(np.linalg.eigvalsh(Cf).min())
    if len(comps_phys) > 1:                                           # interference fringes: wavenumber |separation|/hbar
        sep = max(np.linalg.norm(Mi @ (cen[i] - cen[j])) for i in range(len(cen)) for j in range(len(cen)))
        fine = min(fine, np.pi * hb / sep / 2.0) if sep > 0 else fine
    return State(name, gs.wigner, M, cen, Cf, fine, pure, gs, family)


def gaussian(name, hb, C, centre=(0.0, 0.0)):
    w, V = np.linalg.eigh(C)
    # symplectic frame that makes C round: C = M (hb/2 * k I) M^T with k = sqrt(det C)/(hb/2)
    k = np.sqrt(np.linalg.det(C)) / (hb / 2)
    S = np.linalg.cholesky(C / (k * hb / 2))                          # S S^T = C/(k hb/2), det S = 1
    M = S / np.sqrt(abs(np.linalg.det(S)))
    if abs(k - 1) < 1e-9:
        return _gs_state(name, hb, [Q.gauss_comp(hb, C, centre)], C, M, True, 'A')
    Ci = np.linalg.inv(C)

    def Wf(Z, P, Ci=Ci, c=centre, C=C):
        dZ, dP = Z - c[0], P - c[1]
        return np.exp(-0.5 * (Ci[0, 0] * dZ ** 2 + 2 * Ci[0, 1] * dZ * dP + Ci[1, 1] * dP ** 2)) / (2 * np.pi * np.sqrt(np.linalg.det(C)))
    Mi = np.linalg.inv(M)
    Cf = Mi @ C @ Mi.T
    return State(name, Wf, M, [centre], Cf, np.sqrt(np.linalg.eigvalsh(Cf).min()), False, None, 'A')


def family_A(hb, sig):
    out = [gaussian('A coherent (0,0)', hb, np.eye(2) * hb / 2),
           gaussian('A coherent (0.3,0.2)', hb, np.eye(2) * hb / 2, (0.3, 0.2))]
    for lab, vw in (('sigma^2', sig ** 2), ('sigma', sig), ('4 sigma (M optimum)', 4 * sig), ('30 sigma^2', 30 * sig ** 2)):
        if vw > hb / 2 * 1.0001:
            out.append(gaussian('A squeezed var_w=%s' % lab, hb, Q.pure_cov_vw(hb, vw)))
    out.append(gaussian('A squeezed along w (var_v=4 sigma)', hb, Q.pure_cov_vw(hb, hb ** 2 / (16 * sig))))
    out.append(gaussian('A squeezed rotated, off-centre', hb, Q.pure_cov_vw(hb, 4 * sig, 0.35), (0.6 * sig, -0.9 * sig)))
    for nbar in (0.5, 3.0):
        out.append(gaussian('A thermal nbar=%g' % nbar, hb, np.eye(2) * hb * (nbar + 0.5)))
    out.append(gaussian('A mixed Gaussian var_w=4 sigma', hb, QM @ np.diag([1.5 * hb ** 2 / (16 * sig), 4 * sig]) @ QM))
    return out


def fock_state(name, hb, coeffs, M, centre=(0.0, 0.0), pure=True, family='B'):
    nmax = len(coeffs) - 1
    Mi = np.linalg.inv(M)
    Cf = np.eye(2) * hb / 2 * (2 * nmax + 1)
    fine = 2.0 * np.sqrt(hb / 2 / (2 * nmax + 1))     # about 1/3 of the shortest Laguerre wavelength
    c = np.asarray(coeffs, complex)

    def Wf(Z, P):
        class G_:   # minimal grid stand-in for wigner_fock_frame
            pass
        g = G_(); g.Z, g.P = Z, P; g.integ = lambda F: 1.0
        return Q.wigner_fock_frame(g, hb, c, M, centre)
    return State(name, Wf, M, [centre], Cf, fine, pure, None, family)


def family_B(hb, sig, ns=(0, 1, 2, 3, 5)):
    out = []
    r_opt = 0.5 * np.log(4 * sig / (hb / 2))           # squeeze so that |0> has var_w = 4 sigma
    for n in ns:
        c = [0] * n + [1]
        out.append(fock_state('B Fock %d' % n, hb, c, np.eye(2)))
        out.append(fock_state('B Fock %d squeezed along w' % n, hb, c, frame_vw(r_opt)))
    out.append(fock_state('B Fock 1 off-centre', hb, [0, 1], np.eye(2), (0.6 * sig, 0.3 * sig)))
    return out


def cat_state(name, hb, d, phi, direction=(1.0, 0.0), C=None, M=None, family='C'):
    if C is None:
        C = np.eye(2) * hb / 2
    if M is None:
        M = np.eye(2)
    e = np.asarray(direction, float)
    comps = [Q.gauss_comp(hb, C, tuple(d * e), 1.0), Q.gauss_comp(hb, C, tuple(-d * e), np.exp(1j * phi))]
    return _gs_state(name, hb, comps, C, M, True, family)


def family_C(hb, sig):
    out = []
    sc = np.sqrt(hb / 2)
    for m in (1.5, 3.0, 5.0):
        for phi in (0.0, np.pi / 2, np.pi):
            out.append(cat_state('C cat z0=%.1f sqrt(hbar/2) phi=%.2f' % (m, phi), hb, m * sc, phi))
    r = 0.5 * np.log(4 * sig / (hb / 2))
    Cw = Q.pure_cov_vw(hb, 4 * sig)
    out.append(cat_state('C cat along w (squeezed parts) phi=pi/2', hb, 3 * sc * np.exp(r), np.pi / 2, EW, Cw, frame_vw(r)))
    out.append(cat_state('C cat along v (squeezed parts) phi=pi/2', hb, 3 * sc * np.exp(-r), np.pi / 2, EV, Cw, frame_vw(r)))
    return out


def comb_state(name, hb, sig, K, k0, width_w=None, env=0.6, phases=None, amps=None, family='D'):
    """K Gaussians spaced along w by D = k0 hbar / sigma; their interference has wavenumber k0/sigma along v
    (the ripple period 2 pi sigma / k0 of papers F, L).  Each part has variance width_w^2 along w."""
    D = k0 * hb / sig
    if width_w is None:
        width_w = 1.2 * D
    C = Q.pure_cov_vw(hb, width_w ** 2)
    r = 0.5 * np.log(width_w ** 2 / (hb / 2))
    js = np.arange(K) - (K - 1) / 2
    if amps is None:
        amps = np.exp(-0.5 * (js / (env * K)) ** 2)
    if phases is None:
        phases = np.zeros(K)
    comps = [Q.gauss_comp(hb, C, tuple(j * D * EW), a * np.exp(1j * ph)) for j, a, ph in zip(js, amps, phases)]
    return _gs_state(name, hb, comps, C, frame_vw(r), True, family)


def family_D(hb, sig):
    return [comb_state('D comb K=%d k0=%g' % (K, k0), hb, sig, K, k0) for K in (2, 3, 5, 7) for k0 in (1.0, 2.0, 3.0)]


def family_E(hb, sig, n_pure=8, n_mixed=6, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_pure):
        nmax = int(rng.integers(4, 10))
        c = rng.normal(size=nmax + 1) + 1j * rng.normal(size=nmax + 1)
        r = rng.uniform(0, 1.2)
        out.append(fock_state('E random pure #%d (nmax=%d, r=%.2f)' % (i, nmax, r), hb, c / np.linalg.norm(c), frame_vw(r), family='E'))
    for i in range(n_mixed):
        nmax = int(rng.integers(3, 8)); rank = int(rng.integers(2, 5)); r = rng.uniform(0, 1.2)
        ws = rng.dirichlet(np.ones(rank))
        cs = []
        for k in range(rank):
            c = rng.normal(size=nmax + 1) + 1j * rng.normal(size=nmax + 1)
            cs.append(c / np.linalg.norm(c))
        M = frame_vw(r)
        parts = [fock_state('', hb, c, M) for c in cs]

        def Wf(Z, P, parts=parts, ws=ws):
            return sum(w * p.Wfun(Z, P) for w, p in zip(ws, parts))
        st = State('E random mixed #%d (rank %d, r=%.2f)' % (i, rank, r), Wf, M, [(0, 0)], max((p.cov_frame for p in parts), key=lambda c: c[0, 0]),
                   min(p.fine for p in parts), False, None, 'E')
        out.append(st)
    return out


def all_families(hb, sig):
    return family_A(hb, sig) + family_B(hb, sig) + family_C(hb, sig) + family_D(hb, sig) + family_E(hb, sig)
