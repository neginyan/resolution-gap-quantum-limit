"""qgap.py -- the resolution gap of papers L and M for quantum states (stage FE).

Phase space (z, p); v = (z+p)/sqrt2 (unstable), w = (z-p)/sqrt2 (stable) at the top of the pendulum.
A state is a density operator; its Wigner function W (convention W = (pi hbar)^-1 int psi*(z+y) psi(z-y) e^{2ipy/hbar} dy)
is computed on a uniform periodic grid.  The observer sees varrho = W * N(0, sigma^2 I) with sigma^2 >= hbar/2.

Moyal equation for H = p^2/2 + c*cos z  (c = +1: top, c = -1: bottom), derived in the report:
    dW/dt = -p dW/dz - c (sin z / hbar) [W(z, p + hbar/2) - W(z, p - hbar/2)]
          = -d_z(p W) - d_p(c sin z * Wbar),   Wbar = (1/hbar) int_{-hbar/2}^{hbar/2} W(z, p+u) du.
Quadratic Hamiltonians (saddle, circle) have the classical flux.
Critical rate (paper L, eq. 2, with E[f(X)|Y] varrho replaced by the blurred quantum flux):
    R = int s.(J * N) dy / (sigma^2 int varrho |s|^2 dy),  s = grad ln varrho,   g = (1 - R_top)/sigma.
All convolutions, derivatives, box averages and shifts are spectral (FFT on the periodic box).
"""
import numpy as np

SQ2 = np.sqrt(2.0)


class Grid:
    """Uniform periodic grid in frame coordinates x' = (x1, x2); the physical point is y = M x' (M symplectic, det 1).
    With M = identity the frame is (z, p).  All operators are Fourier multipliers in the physical wavevector M^-T k',
    so an isotropic blur, d/dz, d/dp and the box along p keep their form in any frame."""

    def __init__(self, n=256, Lz=4.0, Lp=4.0, offset=0.5, M=None, centre=(0.0, 0.0)):
        # cell-centred grid (offset 0.5 avoids landing exactly on zeros of Husimi functions at the origin)
        n1, n2 = (n, n) if np.isscalar(n) else n
        self.n, self.n1, self.n2, self.Lz, self.Lp = n1, n1, n2, Lz, Lp
        self.M = np.eye(2) if M is None else np.asarray(M, float)
        assert abs(np.linalg.det(self.M) - 1) < 1e-12
        self.dz, self.dp = 2 * Lz / n1, 2 * Lp / n2
        self.z = -Lz + (np.arange(n1) + offset) * self.dz         # frame coordinates (physical z, p when M = I)
        self.p = -Lp + (np.arange(n2) + offset) * self.dp
        X1, X2 = np.meshgrid(self.z, self.p, indexing='ij')
        self.Z = self.M[0, 0] * X1 + self.M[0, 1] * X2 + centre[0]
        self.P = self.M[1, 0] * X1 + self.M[1, 1] * X2 + centre[1]
        k1 = 2 * np.pi * np.fft.fftfreq(n1, d=self.dz)
        k2 = 2 * np.pi * np.fft.fftfreq(n2, d=self.dp)
        K1, K2 = np.meshgrid(k1, k2, indexing='ij')
        Mit = np.linalg.inv(self.M).T
        self.KZ = Mit[0, 0] * K1 + Mit[0, 1] * K2
        self.KP = Mit[1, 0] * K1 + Mit[1, 1] * K2
        self.dA = self.dz * self.dp
        self.kz = k1                                               # used by the wavefunction routines (M = I only)

    def integ(self, F):
        return float(np.sum(F) * self.dA)

    # --- spectral operators -------------------------------------------------------------
    def fft(self, F):
        return np.fft.fft2(F)

    def ifft(self, Fh):
        return np.fft.ifft2(Fh).real

    def blur(self, F, var):
        return self.ifft(self.fft(F) * np.exp(-0.5 * var * (self.KZ ** 2 + self.KP ** 2)))

    def dzf(self, F):
        return self.ifft(1j * self.KZ * self.fft(F))

    def dpf(self, F):
        return self.ifft(1j * self.KP * self.fft(F))

    def box_p(self, F, width):
        x = 0.5 * width * self.KP
        return self.ifft(self.fft(F) * np.sinc(x / np.pi))          # np.sinc(t) = sin(pi t)/(pi t)

    def shift_p(self, F, a):
        """F(z, p + a)."""
        return self.ifft(self.fft(F) * np.exp(1j * a * self.KP))


# --- states -----------------------------------------------------------------------------
def wigner_pure_pair(grid, a, b, hbar, zgrid=None):
    """Wigner transform of the operator |a><b| (a, b wavefunctions on grid.z): (pi hbar)^-1 int a(z-y) b*(z+y) e^{2ipy/hbar} dy.
    Complex in general; real for a = b.  y runs over multiples of dz (requires the wavefunctions to decay inside the box)."""
    n, dz = grid.n, grid.dz
    K = n // 2
    ks = np.arange(-K, K + 1)
    J = np.arange(n)[:, None]
    im = J - ks[None, :]                 # index of z - y
    ip = J + ks[None, :]                 # index of z + y
    valid = (im >= 0) & (im < n) & (ip >= 0) & (ip < n)
    C = np.zeros((n, len(ks)), complex)
    C[valid] = a[im[valid]] * np.conj(b[ip[valid]])
    E = np.exp(2j * np.outer(ks * dz, grid.p) / hbar)
    return (C @ E) * dz / (np.pi * hbar)


def wigner_pure(grid, psi, hbar):
    return wigner_pure_pair(grid, psi, psi, hbar).real


def normalize(grid, psi):
    return psi / np.sqrt(np.sum(np.abs(psi) ** 2) * grid.dz)


def gaussian_psi(grid, hbar, z0=0.0, p0=0.0, a=None, c=0.0):
    """Pure Gaussian with Wigner covariance [[a, c], [c, b]], a b - c^2 = hbar^2/4 (a defaults to hbar/2: coherent)."""
    if a is None:
        a = hbar / 2
    z = grid.z
    psi = np.exp(-(z - z0) ** 2 / (4 * a) + 1j * c * (z - z0) ** 2 / (2 * hbar * a) + 1j * p0 * (z - z0) / hbar)
    return normalize(grid, psi)


def gaussian_cov_rotated(hbar, var_v, var_w, extra=1.0):
    """Wigner covariance in (z, p) of a Gaussian with variances var_v, var_w along v, w (no v-w correlation).
    Pure iff var_v * var_w = hbar^2/4 (extra = 1 records nothing; mixed if the product is larger)."""
    Q = np.array([[1, 1], [1, -1]]) / SQ2        # columns: v, w directions in (z, p)
    return Q @ np.diag([var_v, var_w]) @ Q.T


def psi_from_cov(grid, hbar, C, z0=0.0, p0=0.0):
    a, c = C[0, 0], C[0, 1]
    return gaussian_psi(grid, hbar, z0, p0, a=a, c=c)


def wigner_gaussian(grid, C, mu=(0.0, 0.0)):
    Ci = np.linalg.inv(C)
    dZ, dP = grid.Z - mu[0], grid.P - mu[1]
    q = Ci[0, 0] * dZ ** 2 + 2 * Ci[0, 1] * dZ * dP + Ci[1, 1] * dP ** 2
    return np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(np.linalg.det(C)))


def fock_psi(grid, hbar, n, omega=1.0, z0=0.0):
    """Oscillator eigenfunction n with frequency omega (width sqrt(hbar/omega)), centred at z0."""
    x = (grid.z - z0) * np.sqrt(omega / hbar)
    h0 = np.ones_like(x)
    if n == 0:
        H = h0
    else:
        h1 = 2 * x
        Hm, H = h0, h1
        for k in range(1, n):
            Hm, H = H, 2 * x * H - 2 * k * Hm
    psi = H * np.exp(-x ** 2 / 2)
    return normalize(grid, psi.astype(complex))


def fock_basis(grid, hbar, nmax, omega=1.0):
    return [fock_psi(grid, hbar, n, omega) for n in range(nmax + 1)]


def wigner_mixed(grid, hbar, weights, psis):
    return sum(w * wigner_pure(grid, ps, hbar) for w, ps in zip(weights, psis))


# --- dynamics -----------------------------------------------------------------------------
def flux(grid, W, kind, hbar, quantum=True, kick=None):
    """Phase-space flux J with dW/dt = -div J.  kind: 'top', 'bot', 'sad', 'circ'.
    quantum=False: classical flux (sin z W).  kick: width of the box (default hbar; a wrong value is a power check)."""
    Z, P = grid.Z, grid.P
    Jz = P * W
    if kind in ('top', 'bot'):
        c = 1.0 if kind == 'top' else -1.0
        Wb = grid.box_p(W, hbar if kick is None else kick) if quantum else W
        Jp = c * np.sin(Z) * Wb
    elif kind == 'sad':
        Jp = Z * W
    elif kind == 'circ':
        Jp = -Z * W
    else:
        raise ValueError(kind)
    return Jz, Jp


def dWdt(grid, W, kind, hbar, quantum=True, kick=None):
    Jz, Jp = flux(grid, W, kind, hbar, quantum, kick)
    return -(grid.dzf(Jz) + grid.dpf(Jp))


def hamiltonian_apply(grid, psi, hbar, kind):
    """H psi for H = p^2/2 + V(z), spectral kinetic term (wavefunction on grid.z, periodic box)."""
    kz = 2 * np.pi * np.fft.fftfreq(grid.n, d=grid.dz)
    kin = np.fft.ifft(0.5 * (hbar * kz) ** 2 * np.fft.fft(psi))
    V = {'top': np.cos(grid.z), 'bot': -np.cos(grid.z), 'sad': -0.5 * grid.z ** 2, 'circ': 0.5 * grid.z ** 2}[kind]
    return kin + V * psi


def dWdt_schrodinger(grid, psi, hbar, kind):
    """Wigner function of d(rho)/dt = -(i/hbar)[H, rho] for rho = |psi><psi|."""
    phi = -1j / hbar * hamiltonian_apply(grid, psi, hbar, kind)
    return (wigner_pure_pair(grid, phi, psi, hbar) + wigner_pure_pair(grid, psi, phi, hbar)).real


def evolve(grid, psi, hbar, kind, t, nsteps=200):
    """Split-step (Strang) evolution of psi under H for time t."""
    kz = 2 * np.pi * np.fft.fftfreq(grid.n, d=grid.dz)
    V = {'top': np.cos(grid.z), 'bot': -np.cos(grid.z)}[kind]
    dt = t / nsteps
    half = np.exp(-0.5j * dt * V / hbar)
    kin = np.exp(-0.5j * dt * hbar * kz ** 2)
    for _ in range(nsteps):
        psi = half * np.fft.ifft(kin * np.fft.fft(half * psi))
    return psi


# --- the observer ---------------------------------------------------------------------------
class Observer:
    """Everything the observer sees of W at blur sigma: varrho, s, A, B, J and the rates."""

    def __init__(self, grid, W, sigma, hbar, floor=1e-14):
        self.g, self.W, self.sigma, self.hbar = grid, W, sigma, hbar
        rho = grid.blur(W, sigma ** 2)
        self.mask = rho > floor * rho.max()
        self.rho = np.where(self.mask, rho, 0.0)
        safe = np.where(self.mask, rho, 1.0)
        self.sz = np.where(self.mask, grid.dzf(rho) / safe, 0.0)
        self.sp = np.where(self.mask, grid.dpf(rho) / safe, 0.0)
        self.sv = (self.sz + self.sp) / SQ2
        self.sw = (self.sz - self.sp) / SQ2
        s2 = sigma ** 2
        self.A = s2 * grid.integ(self.rho * self.sw ** 2)
        self.B = s2 * grid.integ(self.rho * self.sv ** 2)
        self.J = self.A + self.B
        self.mass = grid.integ(self.rho)
        # at and just above the cut, Husimi zeros make s ~ 1/r; the log form of the rate converges there
        self.form = 'log' if sigma ** 2 - hbar / 2 < 0.1 * sigma ** 2 else 'score'
        self.min_rho = float(rho.min() / rho.max())

    def E(self, F):
        return self.g.integ(self.rho * F)

    def rate(self, Jz, Jp):
        Bz = self.g.blur(Jz, self.sigma ** 2)
        Bp = self.g.blur(Jp, self.sigma ** 2)
        num = self.g.integ(np.where(self.mask, self.sz * Bz + self.sp * Bp, 0.0))
        return num / (self.J)                        # J = sigma^2 E|s|^2

    def rate_log(self, Jz, Jp):
        """Same rate after integration by parts: int s.(J*N) = int ln(varrho) d(varrho)/dt  (d varrho/dt = -div(J*N)).
        Near zeros of varrho (Husimi zeros at the cut) the integrand has only a log singularity instead of 1/r."""
        g = self.g
        divG = g.dzf(g.blur(Jz, self.sigma ** 2)) + g.dpf(g.blur(Jp, self.sigma ** 2))
        lnr = np.log(np.maximum(self.rho, 1e-300))
        lnr = np.where(self.mask, lnr, np.log(self.rho.max() * 1e-14))
        return -g.integ(lnr * divG) / self.J

    def R(self, kind, quantum=True, kick=None, form=None):
        J = flux(self.g, self.W, kind, self.hbar, quantum, kick)
        form = form or getattr(self, 'form', 'score')
        return self.rate_log(*J) if form == 'log' else self.rate(*J)

    def gap(self, quantum=True):
        return (1.0 - self.R('top', quantum)) / self.sigma

    def terms(self):
        """Gap decomposition  sigma J g_Q = Gamma + E2 + R'_W + N_Moyal  (papers L, M; quantum terms new)."""
        g, sig = self.g, self.sigma
        st_w, st_v, st_p = sig * self.sw, sig * self.sv, sig * self.sp
        yz = g.Z
        phi0 = 1 - np.cos(yz)
        A0w = self.E(st_w ** 2 * (1 - 0.25 * phi0))
        N0 = 0.5 * self.E(st_v ** 2 * phi0)
        Gam = 2 * A0w + N0
        safe = np.where(self.mask, self.rho, 1.0)
        Wzz = np.where(self.mask, sig ** 2 * g.dzf(g.dzf(self.rho)) / safe, 0.0)
        E2 = 0.5 * sig * self.E(st_p * np.sin(yz) * Wzz)
        sJg_Q = self.J * (1 - self.R('top', True))
        sJg_W = self.J * (1 - self.R('top', False))     # classical form of the formula with the signed W
        Nm = sJg_Q - sJg_W
        Rp = sJg_W - Gam - E2
        N_cl = sJg_W - 2 * self.A                       # N of Prop. 4 of paper L, with the signed W
        # leading order of N_Moyal:  box - I = (hbar^2/24) d_p^2 + O(hbar^4) acting on h = s_p * N
        h = g.blur(self.sp, sig ** 2)
        Nm_lead = -(self.hbar ** 2 / 24) * g.integ(np.sin(yz) * self.W * g.dpf(g.dpf(h)))
        # non-Gaussianity of varrho on the scale sigma: sigma^3 |d_p^3 ln varrho| (zero for Gaussian varrho)
        d3 = np.where(self.mask, sig ** 3 * g.dpf(g.dpf(self.sp)), 0.0)
        D3 = float(np.sqrt(self.E(d3 ** 2)))
        # proved bound (Peano kernel of the box, posterior of sin under W):
        #   |N_Moyal| <= hbar^2/24 * e^{hbar kappa/4} * sup_{|t|<=hbar/2} int |d_p^3 ln varrho|(y) varrho(y - t e_p) dy
        st2 = sig ** 2 - self.hbar / 2
        kap = sig ** 2 / st2 if st2 > 0 else np.inf
        a3 = np.abs(d3) / sig ** 3
        E3 = max(g.integ(a3 * np.maximum(g.shift_p(self.rho, t), 0.0)) for t in (-self.hbar / 2, -self.hbar / 4, 0.0, self.hbar / 4, self.hbar / 2))
        Nm_bound = self.hbar ** 2 / 24 * np.exp(self.hbar * kap / 4) * E3
        big = self.rho > 1e-8 * self.rho.max()
        post = np.abs(g.blur(np.sin(yz) * self.W, sig ** 2)[big] / self.rho[big]).max()
        return dict(A=self.A, B=self.B, J=self.J, Gamma=Gam, A0w=A0w, N0=N0, E2=E2, Rprime=Rp, N_Moyal=Nm,
                    N_W=N_cl, sJg_Q=sJg_Q, g_Q=sJg_Q / (sig * self.J), g_W=sJg_W / (sig * self.J),
                    g_m=2 * self.A / (sig * self.J), ratio=(E2 + Rp + Nm) / Gam, N_Moyal_lead=Nm_lead, D3=D3,
                    N_Moyal_bound=Nm_bound, post_sin_max=float(post), post_sin_bound=float(np.exp(self.hbar * kap / 4)),
                    W_L1=float(g.integ(np.abs(self.W))))

    # --- quantities of the static core (paper L, Theorem 9 and Lemma 10) --------------------------
    def core(self, tau=0.1):
        g, sig = self.g, self.sigma
        safe = np.where(self.mask, self.rho, 1.0)
        lnr = np.where(self.mask, np.log(safe), 0.0)
        dpp = np.where(self.mask, g.dpf(g.dpf(self.rho)) / safe, 0.0)     # rho_pp / rho
        dzz = np.where(self.mask, g.dzf(g.dzf(self.rho)) / safe, 0.0)
        dzp = np.where(self.mask, g.dzf(g.dpf(self.rho)) / safe, 0.0)
        # Hessian of ln rho:  d_ij ln rho = rho_ij/rho - s_i s_j
        Hzz, Hpp, Hzp = dzz - self.sz ** 2, dpp - self.sp ** 2, dzp - self.sz * self.sp
        Dp = sig ** 2 * (Hpp + 0.5 * self.sp ** 2)
        st_p, st_w = sig * self.sp, sig * self.sw
        yz = g.Z
        Sp = self.E(np.sin(yz) ** 2 * st_p ** 2)
        ms = self.E(np.sin(yz) ** 2)
        lhs_IT = sig * self.E(np.cos(yz) * st_p ** 2)
        rhs_IT = 2 * SQ2 * self.E(np.sin(yz) * Dp * st_w)
        bT = self.E(np.sin(yz) ** 2 * Dp ** 2)
        Iz = sig ** 2 * self.E(self.sz ** 2)
        Wzz = sig ** 2 * dzz
        Xi2 = self.E(Wzz ** 2)
        # Htilde = -sigma^2 Hess ln rho; its largest eigenvalue (classically <= 1)
        a, b, c = -sig ** 2 * Hzz, -sig ** 2 * Hpp, -sig ** 2 * Hzp
        lam_max = 0.5 * (a + b) + np.sqrt(0.25 * (a - b) ** 2 + c ** 2)
        lam_min = 0.5 * (a + b) - np.sqrt(0.25 * (a - b) ** 2 + c ** 2)
        w = self.rho > 1e-6 * self.rho.max()
        return dict(lhs_IT=lhs_IT, rhs_IT=rhs_IT, bT=bT, Sp=Sp, ms=ms, Iz=Iz, Xi2=Xi2,
                    Ht_max=float(lam_max[w].max()), Ht_min=float(lam_min[w].min()), Dp2=self.E(Dp ** 2))

    def entropy(self):
        r = self.rho[self.mask]
        return -float(np.sum(r * np.log(r)) * self.g.dA)


def moments(grid, W):
    m = grid.integ(W)
    ez = grid.integ(W * grid.Z) / m
    ep = grid.integ(W * grid.P) / m
    vz = grid.integ(W * (grid.Z - ez) ** 2) / m
    vp = grid.integ(W * (grid.P - ep) ** 2) / m
    return dict(mass=m, ez=ez, ep=ep, var_z=vz, var_p=vp)


# --- analytic Wigner functions on the grid -----------------------------------------------------------
class GaussSum:
    """psi(z) = sum_j c_j exp(-a_j (z - x_j)^2 + i b_j (z - x_j)),  a_j complex with Re a_j > 0, b_j = p_j / hbar.
    A pure Gaussian with Wigner covariance [[cz, czp], [czp, cp]] (cz cp - czp^2 = hbar^2/4) and centre (x, p) has
    a = 1/(4 cz) - i czp/(2 hbar cz)."""

    def __init__(self, hbar, comps):
        self.hbar = hbar
        self.c = np.array([cp[0] for cp in comps], complex)
        self.a = np.array([cp[1] for cp in comps], complex)
        self.x = np.array([cp[2] for cp in comps], float)
        self.b = np.array([cp[3] for cp in comps], float) / hbar

    @staticmethod
    def a_from_cov(hbar, cz, czp):
        return 1.0 / (4 * cz) - 1j * czp / (2 * hbar * cz)

    def psi(self, z):
        out = np.zeros_like(np.asarray(z, float), dtype=complex)
        for c, a, x, b in zip(self.c, self.a, self.x, self.b):
            out += c * np.exp(-a * (z - x) ** 2 + 1j * b * (z - x))
        return out

    def wigner(self, Z, P):
        hb = self.hbar
        W = np.zeros(Z.shape, complex)
        for j in range(len(self.c)):
            for k in range(len(self.c)):
                aj, ak = self.a[j], np.conj(self.a[k])
                al = aj + ak
                dzj, dzk = Z - self.x[j], Z - self.x[k]
                be = 2 * aj * dzj - 1j * self.b[j] - 2 * ak * dzk - 1j * self.b[k] + 2j * P / hb
                ga = -aj * dzj ** 2 + 1j * self.b[j] * dzj - ak * dzk ** 2 - 1j * self.b[k] * dzk
                W += self.c[j] * np.conj(self.c[k]) * np.sqrt(np.pi / al) * np.exp(be ** 2 / (4 * al) + ga)
        return W.real / (np.pi * hb)


def gauss_comp(hbar, C, centre=(0.0, 0.0), coef=1.0):
    """Component (c, a, x, p) of a pure Gaussian with Wigner covariance C (2x2, det C = hbar^2/4) and centre."""
    return (coef, GaussSum.a_from_cov(hbar, C[0, 0], C[0, 1]), centre[0], centre[1])


def pure_cov_vw(hbar, var_w, theta=0.0):
    """Pure Gaussian covariance with variance var_w along w and hbar^2/(4 var_w) along v, then rotated by theta."""
    Qm = np.array([[1, 1], [1, -1]]) / SQ2      # columns v, w
    C = Qm @ np.diag([hbar ** 2 / (4 * var_w), var_w]) @ Qm.T
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return R @ C @ R.T


def wigner_from_gausssum(grid, gs):
    W = gs.wigner(grid.Z, grid.P)
    return W / grid.integ(W)


def _laguerre(n, alpha, x):
    if n == 0:
        return np.ones_like(x)
    L0, L1 = np.ones_like(x), 1 + alpha - x
    for k in range(1, n):
        L0, L1 = L1, ((2 * k + 1 + alpha - x) * L1 - (k + alpha) * L0) / (k + 1)
    return L1


def wigner_fock_frame(grid, hbar, coeffs, M=None, centre=(0.0, 0.0)):
    """Wigner function of sum_n coeffs[n] |n> (oscillator basis of frequency 1), mapped by the symplectic matrix M
    (W(x) = W_0(M^-1 (x - centre))).  Cross terms W_mn from the Laguerre formula."""
    from math import factorial
    if M is None:
        M = np.eye(2)
    Mi = np.linalg.inv(M)
    X = Mi[0, 0] * (grid.Z - centre[0]) + Mi[0, 1] * (grid.P - centre[1])
    Pp = Mi[1, 0] * (grid.Z - centre[0]) + Mi[1, 1] * (grid.P - centre[1])
    r2 = (X ** 2 + Pp ** 2) / hbar
    zc = np.sqrt(2.0 / hbar) * (X - 1j * Pp)
    W = np.zeros(grid.Z.shape, complex)
    c = np.asarray(coeffs, complex)
    for m in range(len(c)):
        for n in range(len(c)):
            if c[m] == 0 or c[n] == 0:
                continue
            if m >= n:
                Wmn = (-1) ** n * np.sqrt(factorial(n) / factorial(m)) * zc ** (m - n) * np.exp(-r2) * _laguerre(n, m - n, 2 * r2)
            else:
                Wmn = np.conj((-1) ** m * np.sqrt(factorial(m) / factorial(n)) * zc ** (n - m) * np.exp(-r2) * _laguerre(m, n - m, 2 * r2))
            W += c[m] * np.conj(c[n]) * Wmn
    W = W.real / (np.pi * hbar)
    return W / grid.integ(W)


def symplectic(theta=0.0, r=0.0, phi=0.0):
    """Rotation by theta after squeezing by e^{-r} along the axis at angle phi (det = 1)."""
    R = lambda t: np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return R(theta) @ R(phi) @ np.diag([np.exp(-r), np.exp(r)]) @ R(-phi)
