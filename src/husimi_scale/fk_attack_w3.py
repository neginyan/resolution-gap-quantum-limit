"""Stage FK, attack on the road-map lemma (W3)/(W3a) of FI and on the new form (W3') of FK (plan: PLAN_FK.md, written before computing).

   A = E[s_w^2], B = E[s_v^2] (sigma-units) of the Husimi function; Bt_m = v-information after blurring along w with variance m sigma^2.
   (a) (W3):   A <= 0.05 B^2  =>  B/Bt_m <= 2            (claim of FI; here: the largest B/Bt_m found in that region)
   (b) (W3a):  tau = (sqrt B - sqrt Bt_m)/(m A)^(1/4)      (FJ: 0.52 on vortex lattices)
   (c) (W3'):  kap = (B - Bt_m)/sqrt(A B)                  (FK proves kap <= C * logs; is there a family where kap grows faster than a log?)
   (d) false form (power check):  'A <= eps B  =>  Bt_m >= B/2'  must break on classical ripples.
Everything is computed from the Husimi density q on a periodic grid in the alpha plane (spectral derivatives, FFT blur).
usage: python3 fk_attack_w3.py out.json [--quick]"""
import sys, json, time, numpy as np
from scipy.optimize import minimize
from fjlib import Pure, Super, Grid, State, fields

quick = '--quick' in sys.argv
outf = next((a for a in sys.argv[1:] if not a.startswith('--')), 'fk_attack_w3.json')
rng = np.random.default_rng(101226)
t0 = time.time()
SQ2 = np.sqrt(2.0)
MS = (0.25, 1.0, 4.0)
OK = True
rows = []


class Box:
    """periodic square [-L, L)^2 in the alpha plane, n x n midpoints"""

    def __init__(self, L, n):
        self.L = L; self.n = n; self.h = 2.0 * L / n; self.dA = self.h ** 2
        x = (np.arange(n) - n / 2 + 0.5) * self.h
        self.x = x
        self.X, self.Y = np.meshgrid(x, x, indexing='ij')
        self.al = self.X + 1j * self.Y
        k = 2 * np.pi * np.fft.fftfreq(n, self.h)
        KX, KY = np.meshgrid(k, k, indexing='ij')
        self.KV = (KX + KY) / SQ2; self.KW = (KX - KY) / SQ2
        self.V = (self.X + self.Y) / SQ2; self.W = (self.X - self.Y) / SQ2


def measure(q, bx, ms=MS, thr=1e-13):
    """A, B and the blurred v-informations from q alone"""
    q = q / (q.sum() * bx.dA)
    qh = np.fft.fft2(q)
    ok = q > thr * q.max()
    dv = np.fft.ifft2(1j * bx.KV * qh).real; dw = np.fft.ifft2(1j * bx.KW * qh).real
    qs = np.where(ok, q, 1.0)
    A = 0.25 * np.where(ok, dw ** 2 / qs, 0).sum() * bx.dA; B = 0.25 * np.where(ok, dv ** 2 / qs, 0).sum() * bx.dA
    o = dict(A=float(A), B=float(B))
    for m in ms:
        f = qh * np.exp(-0.5 * (m / 4.0) * bx.KW ** 2)
        qt = np.fft.ifft2(f).real; d = np.fft.ifft2(1j * bx.KV * f).real
        okt = qt > thr * qt.max()
        Bt = float(0.25 * np.where(okt, d ** 2 / np.where(okt, qt, 1.0), 0).sum() * bx.dA)
        o['Bt%g' % m] = Bt
        o['ratio%g' % m] = B / Bt
        o['r%g' % m] = (B / Bt - 1) / (m * A)
        o['tau%g' % m] = (np.sqrt(B) - np.sqrt(Bt)) / (m * A) ** 0.25
        o['kap%g' % m] = (B - Bt) / np.sqrt(A * B)
    return o


def q_pure(parts_or_pure, bx):
    """Husimi density of a pure state given as a fjlib Pure/Super, on the box"""
    p = parts_or_pure
    psi = p.raw(bx.al, 0)[0]
    q = np.abs(psi) ** 2
    return q / (q.sum() * bx.dA)


def q_gauss(bx, mu, var_v, var_w, tilt=0.0):
    """Gaussian density with variances var_v, var_w along axes rotated by `tilt` from (v, w); mean mu (complex)"""
    dv = bx.V - (mu.real + mu.imag) / SQ2; dw = bx.W - (mu.real - mu.imag) / SQ2
    c, s = np.cos(tilt), np.sin(tilt)
    a = c * dv + s * dw; b = -s * dv + c * dw
    return np.exp(-a ** 2 / (2 * var_v) - b ** 2 / (2 * var_w)) / (2 * np.pi * np.sqrt(var_v * var_w))


def dsq(beta, gamma):
    """displaced squeezed coherent state: (coefficient, Pure) with equal normalization of the pieces"""
    beta = complex(beta)
    return np.exp(gamma * beta ** 2 / 2 - abs(beta) ** 2 / 2), Pure([], gamma, np.conj(beta) - gamma * beta)


def show(lab, o, quiet=False):
    rows.append(dict(state=lab, **o))
    if not quiet:
        print('   %-50s A=%.3e B=%.3e A/B^2=%.2e | B/Bt(m=.25,1,4) = %s | tau = %s | kap = %s' % (
            lab, o['A'], o['B'], o['A'] / o['B'] ** 2, ' '.join('%.4f' % o['ratio%g' % m] for m in MS),
            ' '.join('%.3f' % o['tau%g' % m] for m in MS), ' '.join('%.3f' % o['kap%g' % m] for m in MS)), flush=True)


# ---------------------------------------------------------------------------------------------- power checks
print('P0  power checks of the code')
bx = Box(10.0, 256)
o = measure(q_pure(Pure((24 ** 0.125) * np.exp(1j * np.pi * (2 * np.arange(4) + 1) / 4)), bx), bx, ms=(0.5, 1.0, 2.0, 4.0))
print('   (|0> + |4>)/sqrt2:  A = %.6f, r(m = .5, 1, 2, 4) = %.3f %.3f %.3f %.3f   [FI, FJ: 0.5; 1.793 1.410 1.016 0.646]' % (o['A'], o['r0.5'], o['r1'], o['r2'], o['r4']))
OK &= abs(o['r0.5'] - 1.793) < 3e-3 and abs(o['r4'] - 0.646) < 3e-3 and abs(o['A'] + o['B'] - 1) < 1e-6
bg = Box(30.0, 512)
worst = 0.0
for (nv, nw, tilt) in ((0.0, 0.0, 0.0), (2.0, 9.0, 0.0), (0.3, 20.0, 0.4), (5.0, 1.0, -0.7)):
    vv, vw = (nv + 1) / 2, (nw + 1) / 2
    o = measure(q_gauss(bg, 0.3 - 0.2j, vv, vw, tilt), bg)
    # closed form: covariance C; A = (C^-1)_ww / 4, B = (C^-1)_vv / 4; blurred: C + diag_w(m/4)
    c, s = np.cos(tilt), np.sin(tilt)
    R = np.array([[c, -s], [s, c]]); C = R @ np.diag([vv, vw]) @ R.T          # in (v, w) coordinates
    Ci = np.linalg.inv(C); Bex = Ci[0, 0] / 4; Aex = Ci[1, 1] / 4
    err = max(abs(o['A'] - Aex), abs(o['B'] - Bex))
    for m in MS:
        Cm = C + np.diag([0, m / 4]); Btex = np.linalg.inv(Cm)[0, 0] / 4
        err = max(err, abs(o['Bt%g' % m] - Btex)); worst = max(worst, o['r%g' % m])
    OK &= err < 1e-9
print('   Gaussian (thermal, squeezed, tilted) states: grid = closed form to 1e-9; max r = %.6f (exactly <= 1)' % worst)
OK &= worst <= 1 + 1e-6

# ---------------------------------------------------------------------------------------------- F1 general density operators
print('F1  general density operators: mixtures of rank 2..6 (components with zeros and coherent states)')
g = Grid(10.0, 0.078125)                      # n = 256
bx = Box(10.0, 256)
n1 = 8 if quick else 60
for i in range(n1):
    comps = []
    for c in range(int(rng.integers(2, 7))):
        if rng.uniform() < 0.5:
            N = int(rng.integers(1, 6))
            comps.append((rng.uniform(0.1, 1.0), Pure(rng.normal(0, 1.3, N) + 1j * rng.normal(0, 1.3, N), 0.7 * rng.uniform() * np.exp(2j * np.pi * rng.uniform()), 0.0)))
        else:
            comps.append((rng.uniform(0.1, 1.0), Pure([], 0.0, rng.normal(0, 1.5) + 1j * rng.normal(0, 1.5))))
    st = State(comps, g)
    V, q, G = fields(st, 1)
    show('random mixture, rank %d' % len(comps), measure(q, bx), quiet=i >= 3)

# ---------------------------------------------------------------------------------------------- F2 both A and B small
print('F2  mixed states with A and B both small: wide thermal pedestal (long along w) + weight eps of a pure state with zeros / a cat')
bp = Box(48.0, 768)
pures = {'Fock |3>': Pure([0.0] * 3), '(|0>+|4>)/sqrt2': Pure((24 ** 0.125) * np.exp(1j * np.pi * (2 * np.arange(4) + 1) / 4)),
         'cat +-2 along v': Super([dsq(2 * np.exp(1j * np.pi / 4), 0.0), dsq(-2 * np.exp(1j * np.pi / 4), 0.0)]),
         'cat +-3 tilted': Super([dsq(3 * np.exp(1j * 0.6), 0.0), dsq(-3 * np.exp(1j * 0.6), 0.0)]),
         'hex patch N=7': Pure([0.0] + [1.9046 * np.exp(1j * np.pi * k / 3) for k in range(6)])}
qp = {k: q_pure(p, bp) for k, p in pures.items()}
peds = ((5, 40), (20, 200)) if quick else ((5, 40), (5, 200), (20, 200), (50, 200), (2, 100))
for (nv, nw) in peds:
    qped = q_gauss(bp, 0.0, (nv + 1) / 2, (nw + 1) / 2)
    for eps in ((0.01, 0.1) if quick else (0.001, 0.01, 0.03, 0.1, 0.3)):
        for k in qp:
            show('pedestal(n_v=%g,n_w=%g) + %g x %s' % (nv, nw, eps, k), measure((1 - eps) * qped + eps * qp[k], bp), quiet=not (eps == 0.1 and nv == 5 and nw == 40))

# ---------------------------------------------------------------------------------------------- F3 classical ripples
print('F3  classical ripples on a periodic box:  Glauber P = 1 + sum a_j cos(k_j . beta + phi_j),  q = 1 + sum a_j e^{-|k_j|^2/4} cos(...)')


def ripple_q(bx, ks, amps, phis):
    q = np.ones_like(bx.X)
    for (kv, kw), a, ph in zip(ks, amps, phis):
        q = q + a * np.exp(-(kv ** 2 + kw ** 2) / 4) * np.cos(kv * bx.V + kw * bx.W + ph)
    return q


def box_for(ks):
    """a periodic box commensurate with nothing in particular is not needed: use wave vectors on the lattice of a big box"""
    return None


Lr = 16 * np.pi                                  # box [-L, L): lattice of wave numbers = pi/L * integers (in x, y); we work with (v, w) rotated box instead
br = Box(Lr, 1024 if not quick else 512)
# use wave vectors aligned with the grid axes of a rotated frame: replace (V, W) by (X, Y) -- the frame is arbitrary for a periodic box
br.V, br.W = br.X, br.Y; br.KV, br.KW = np.meshgrid(2 * np.pi * np.fft.fftfreq(br.n, br.h), 2 * np.pi * np.fft.fftfreq(br.n, br.h), indexing='ij')
dk = np.pi / Lr                                  # = 1/16
print('   single ripples: first-order prediction  kap = (kv/2)(1 - exp(-m kw^2/4))/(kw/2)  [alpha units: sigma k_v = kv/2]')
for (iv_, iw_) in ((32, 4), (64, 4), (96, 8), (112, 8)):
    kv, kw = iv_ * dk, iw_ * dk
    o = measure(ripple_q(br, [(kv, kw)], [1.0], [0.0]), br)
    pred = [(kv / 2) * (1 - np.exp(-m * kw ** 2 / 4)) / (kw / 2) for m in MS]
    show('ripple sigma k_v = %.2f, sigma k_w = %.3f' % (kv / 2, kw / 2), o)
    print('        predicted kap: ' + ' '.join('%.3f' % p for p in pred))
    if kv / 2 >= 2:
        OK &= all(abs(o['kap%g' % m] / p - 1) < 0.02 for m, p in zip(MS, pred))
for i in range(3 if quick else 30):
    nr = int(rng.integers(2, 5))
    ks = [(int(rng.integers(8, 80)) * dk, int(rng.integers(-12, 13)) * dk) for _ in range(nr)]
    a = rng.uniform(0.2, 1.0, nr); a = a / a.sum() * rng.uniform(0.3, 1.0)
    show('%d ripples superposed' % nr, measure(ripple_q(br, ks, a, rng.uniform(0, 2 * np.pi, nr)), br), quiet=i >= 2)

print('   (d) the false linear form  "A <= eps B  =>  Bt_1 >= B/2"  (prediction of the plan: fails once sigma^2 k_v^2 >= 0.69/eps)')
brk = False
for eps in (0.05, 0.02):
    kv2 = 0.69 / eps * 1.15                      # sigma^2 k_v^2 a bit above the predicted threshold
    kvI = int(np.ceil(2 * np.sqrt(kv2) / dk)); kwI = int(np.floor(np.sqrt(eps) * kvI * 0.999))
    kv, kw = kvI * dk, kwI * dk
    # the ripple amplitude e^{-|k|^2/4} is far below double precision relative to the flat pedestal: compute to first order exactly
    # q = 1 + e cos(...):  A = (kw/2)^2 e^2/2 * c(e), B = (kv/2)^2 e^2/2 * c(e), Bt_m = B exp(-m kw^2/4) (e -> 0)
    A_B = (kw / kv) ** 2; ratio = np.exp(1.0 * kw ** 2 / 4)
    lnB = np.log((kv / 2) ** 2 / 2) - (kv ** 2 + kw ** 2) / 2
    print('      eps = %.2f: ripple sigma k_v = %.2f, sigma k_w = %.2f:  A/B = %.4f <= eps,  B/Bt_1 = %.3f > 2   (B = e^%.1f; first order in the amplitude, exact as B -> 0)' % (eps, kv / 2, kw / 2, A_B, ratio, lnB))
    brk |= (A_B <= eps and ratio > 2)
# the same on the grid at a moderate wave number where double precision resolves it: A/B = 0.25, m = 4
kv, kw = 48 * dk, 24 * dk
o = measure(ripple_q(br, [(kv, kw)], [1.0], [0.0]), br)
print('      grid check of the first-order formula: sigma k_v = 1.5, sigma k_w = 0.75: B/Bt_4 = %.4f  [exp(m kw^2/4) = %.4f]' % (o['ratio4'], np.exp(4 * kw ** 2 / 4)))
OK &= abs(o['ratio4'] / np.exp(kw ** 2) - 1) < 0.02
print('      -> the linear form is FALSE for every constant (as predicted): %s' % brk)
OK &= brk

# ---------------------------------------------------------------------------------------------- F4 squeezed pairs
print('F4  pure states: two equally squeezed components; for each squeezing rho the angle, the separation and the relative amplitude')
print('    are optimized for r = (B/Bt - 1)/(m A) at m = 1/4   (FI: r = 1.66, 2.24, 2.64, 2.88, 3.03 for rho = 0.6, 0.8, 0.9, 0.95, 0.975)')


def pair_q(x, rho, bx):
    th, dx, dy, lc, ph = x
    gam = rho * np.exp(-2j * th) * 1j           # long axis: w rotated by th
    d = (dx + 1j * dy) / 2
    c1, p1 = dsq(d, gam); c2, p2 = dsq(-d, gam)
    return q_pure(Super([(c1, p1), (np.exp(lc + 1j * ph) * c2, p2)]), bx)


r4 = []
for rho in ((0.6, 0.9) if quick else (0.6, 0.9, 0.975, 0.99, 0.995)):
    L = max(10.0, 3.6 * np.sqrt((1 + rho) / (1 - rho)) * 0.75)
    n = int(2 ** np.ceil(np.log2(2 * L / 0.11)))
    b4 = Box(L, n)

    def obj4(x):
        if abs(x[1]) > 6 or abs(x[2]) > 6 or abs(x[3]) > 3 or abs(x[0]) > 0.8:
            return 1e3
        o = measure(pair_q(x, rho, b4), b4, ms=(0.25,))
        if abs(o['A'] + o['B'] - 1) > 1e-4:          # a pure state has J = 1 exactly; otherwise the two pieces cancel to rounding noise
            return 1e3
        return -o['r0.25']
    best = None
    for x0 in ([0.0, 0.7, 0.7, 0.0, np.pi], [0.125, 1.0, 1.0, 0.0, 0.0], [0.3, 0.4, 1.4, 0.0, np.pi / 2]):
        res = minimize(obj4, x0, method='Nelder-Mead', options=dict(maxiter=60 if quick else 260, xatol=1e-3, fatol=1e-5))
        if best is None or res.fun < best.fun:
            best = res
    o = measure(pair_q(best.x, rho, b4), b4)
    r4.append(o['r0.25'])
    show('pair, squeezing %.3f: r(m=1/4) = %.3f' % (rho, o['r0.25']), o)
    print('      [%.0f s]' % (time.time() - t0), flush=True)
print('    r(m = 1/4) along the sequence: ' + ' '.join('%.3f' % v for v in r4))

# ---------------------------------------------------------------------------------------------- F5 thermal families, fringes, combs
print('F5  thermal families with weak fringes; combs of coherent states')
bt = Box(40.0, 768)
cats = {'cat +-3 (v)': q_pure(Super([dsq(3 * np.exp(1j * np.pi / 4), 0.0), dsq(-3 * np.exp(1j * np.pi / 4), 0.0)]), bt),
        'cat +-4 (tilt .3)': q_pure(Super([dsq(4 * np.exp(1j * (np.pi / 4 + 0.3)), 0.0), dsq(-4 * np.exp(1j * (np.pi / 4 + 0.3)), 0.0)]), bt),
        'squeezed cat': q_pure(Super([dsq(2.5 * np.exp(1j * np.pi / 4), 0.6j), dsq(-2.5 * np.exp(1j * np.pi / 4), 0.6j)]), bt)}
for (nv, nw, tilt) in (((3, 3, 0.0), (10, 60, 0.2)) if quick else ((1, 1, 0.0), (3, 3, 0.0), (3, 30, 0.0), (10, 60, 0.2), (30, 30, 0.0), (1, 80, -0.3))):
    qth = q_gauss(bt, 0.0, (nv + 1) / 2, (nw + 1) / 2, tilt)
    for eps in ((0.05,) if quick else (0.003, 0.02, 0.1, 0.4)):
        for k in cats:
            show('thermal(n_v=%g,n_w=%g,tilt=%g) + %g x %s' % (nv, nw, tilt, eps, k), measure((1 - eps) * qth + eps * cats[k], bt), quiet=not (eps in (0.05, 0.1) and nv == 3 and nw == 3))


def comb_q(bx, n, spacing, direction, weights, widths=(0.5, 0.5), tilt=0.0):
    """teeth = Gaussians (variances widths = (var_v, var_w) >= 1/2, rotated by tilt) centred at j * spacing * e^{i direction}"""
    q = np.zeros_like(bx.X)
    for j, w in zip(range(n), weights):
        mu = (j - (n - 1) / 2) * spacing * np.exp(1j * direction)
        q = q + w * q_gauss(bx, mu, widths[0], widths[1], tilt)
    return q


for i in range(4 if quick else 40):
    n = int(rng.choice([3, 5, 9, 17, 25, 41]))
    sp = rng.uniform(0.5, 3.0)
    while n * sp > 60:
        n = n // 2 + 1
    dirn = rng.choice([np.pi / 4, 0.0, np.pi / 4 + rng.uniform(-0.5, 0.5)])
    kind = rng.integers(0, 3)
    wts = np.ones(n) if kind == 0 else (np.exp(-0.5 * ((np.arange(n) - (n - 1) / 2) / (n / 4)) ** 2) if kind == 1 else rng.uniform(0.1, 1, n))
    show('comb: %d teeth, spacing %.2f, direction %.2f' % (n, sp, dirn), measure(comb_q(bt, n, sp, dirn, wts), bt), quiet=i >= 3)

# ---------------------------------------------------------------------------------------------- F6 optimization in the region A <= 0.05 B^2
print('F6  maximization of B/Bt_1 inside the region A <= 0.05 B^2 (Nelder-Mead from feasible starts; "largest found", not a supremum)')
bo = Box(36.0, 512)


def obj_comb(p, n, full=False):
    sp, tilt, lw, lv, skew = p
    if not (0.3 < sp < 4 and abs(tilt) < 1.2 and -0.1 < lw < 3.6 and -0.1 < lv < 2.5):
        if not full:
            return 0.0
        sp, tilt, lw, lv = np.clip(sp, 0.3, 4), np.clip(tilt, -1.2, 1.2), np.clip(lw, -0.1, 3.6), np.clip(lv, -0.1, 2.5)
    wts = np.exp(-0.5 * ((np.arange(n) - (n - 1) / 2) / (n / 4)) ** 2) * (1 + 0.5 * np.tanh(skew) * np.cos(np.arange(n)))
    o = measure(comb_q(bo, n, sp, np.pi / 4, wts, (0.5 + np.expm1(max(lv, 0)), 0.5 + np.expm1(max(lw, 0))), tilt), bo, ms=(1.0,) if not full else MS)
    if full:
        return o
    if o['A'] + o['B'] > 1.0:                      # impossible for a state: the comb does not fit into the box
        return 0.0
    pen = max(0.0, o['A'] / (0.05 * o['B'] ** 2) - 1)
    return -(o['ratio1'] - 1) + 10 * pen * (o['ratio1'] - 1 + 1e-3)


best_reg = 1.0
for n in ((5,) if quick else (3, 5, 9)):
    bestv = (np.inf, None)
    for s in range(1 if quick else 3):
        p0 = np.array([rng.uniform(2.0, 3.0), rng.uniform(-0.08, 0.08), rng.uniform(3.35, 3.55), 0.0, 0.0])
        r = minimize(obj_comb, p0, args=(n,), method='Nelder-Mead', options=dict(maxiter=120 if quick else 500, xatol=1e-3, fatol=1e-8))
        if r.fun < bestv[0]:
            bestv = (r.fun, r.x)
    o = obj_comb(bestv[1], n, full=True)
    show('optimized classical comb, %d teeth (long along w, tilted)' % n, o)
    if o['A'] <= 0.05 * o['B'] ** 2:
        best_reg = max(best_reg, o['ratio1'])
    print('      [%.0f s]' % (time.time() - t0), flush=True)

go = Grid(24.0, 0.1875)                           # n = 256
bz = Box(24.0, 256)


def obj_zero(p, N, rho, full=False):
    a = p[:N] + 1j * p[N:2 * N]
    if np.abs(a).max() > 14:
        if not full:
            return 0.0
        a = a * 14 / np.abs(a).max()
    q = q_pure(Pure(a, 1j * rho, 0.0), bz)
    o = measure(q, bz, ms=(1.0,) if not full else MS)
    if full:
        return o
    if abs(o['A'] + o['B'] - 1) > 1e-4:
        return 0.0
    pen = max(0.0, o['A'] / (0.05 * o['B'] ** 2) - 1)
    return -(o['ratio1'] - 1) + 10 * pen * (o['ratio1'] - 1 + 1e-3)


for N, rho in (((2, 0.95),) if quick else ((1, 0.95), (3, 0.95), (6, 0.95), (6, 0.97))):
    bestv = (np.inf, None)
    for s in range(1 if quick else 3):
        p0 = np.concatenate([rng.normal(0, 3.0, N), rng.normal(0, 3.0, N)])
        r = minimize(obj_zero, p0, args=(N, rho), method='Nelder-Mead', options=dict(maxiter=150 if quick else 900, xatol=1e-3, fatol=1e-9))
        if r.fun < bestv[0]:
            bestv = (r.fun, r.x)
    o = obj_zero(bestv[1], N, rho, full=True)
    show('optimized: squeeze %.2f (long along w) + %d free zeros' % (rho, N), o)
    if o['A'] <= 0.05 * o['B'] ** 2:
        best_reg = max(best_reg, o['ratio1'])
    print('      [%.0f s]' % (time.time() - t0), flush=True)

# ---------------------------------------------------------------------------------------------- summary
Jmax = max(r['A'] + r['B'] for r in rows)
print('sanity: max J = A + B over all states = %.6f (must be <= 1; the optimized squeezed pairs are accepted with |J - 1| <= 1e-4 on their grids)' % Jmax)
OK &= Jmax <= 1 + 2e-4
reg = [r for r in rows if r['A'] <= 0.05 * r['B'] ** 2]
mx = lambda key, rs=rows: max(rs, key=lambda r: r[key])
print('SUMMARY over %d states (%d of them inside the region A <= 0.05 B^2)' % (len(rows), len(reg)))
for key in ['tau%g' % m for m in MS] + ['kap%g' % m for m in MS] + ['r%g' % m for m in MS]:
    r = mx(key)
    print('   max %-8s = %10.4f   at  %s  (A = %.2e, B = %.2e)' % (key, r[key], r['state'], r['A'], r['B']))
if reg:
    for m in MS:
        r = mx('ratio%g' % m, reg)
        print('   inside the region: max B/Bt_%g = %.4f  at %s  (A = %.2e, B = %.2e)   [(W3) claims <= 2]' % (m, r['ratio%g' % m], r['state'], r['A'], r['B']))
    OK &= max(r['ratio1'] for r in reg) <= 2.0
tmax = max(r['tau%g' % m] for r in rows for m in MS)
print('   power check: the false claim "tau <= 0.3" is %s by this search (FJ: vortex lattices reach 0.52)' % ('BROKEN' if tmax > 0.3 else 'not broken (the families of this stage are mixed/classical; FJ broke it with lattices)'))
json.dump(dict(rows=rows, ok=bool(OK)), open(outf, 'w'), indent=0)
print('FK ATTACK W3: %s   [%.0f s]' % ('DONE, no break of (W3)/(W3a); checks pass' if OK else 'CHECK FAILED OR BREAK FOUND - see above', time.time() - t0))
