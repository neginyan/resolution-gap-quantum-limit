"""Numerical evidence (not part of the proof): states WITHOUT a finite first moment of the Husimi function.

Theorem 5 does not assume a finite first moment, int |x| Q(dx) < infinity.  The proof of this (Lemma C3 with Lemma C2) is a limit along
approximating states.  Here the limit is attacked numerically, at widths where a grid computation is possible, on states for
which E|X| = infinity:

  H1  mixtures of coherent states whose momentum has a Cauchy law (tail mass ~ 1/R) or a Student law with nu = 1/2
      (tail mass ~ R^-1/2), placed on the curve z = z_a tanh(p/b) (+ a ripple).  Var(z) <= pi^2 holds.
  H2  pure states: a box wave function (|psi^(p)|^2 ~ p^-2) and psi ~ |z - 0.2|^-1/4 exp(-4 z^2) (|psi^(p)|^2 ~ |p|^-3/2),
      both with a quadratic phase exp(i z^2 / 2 hbar), so that nothing vanishes by symmetry.
      Their Wigner functions are negative somewhere.  Var(z) <= pi^2 holds.
  H3  the mixture of number states with weights ~ 1/(n ln^2 n).  It is rotationally symmetric, so its position variance is
      infinite as well: it tests Lemma C2 (every density operator), not the theorem.

Checked along the approximating sequences (cut-off R = 8, 16, 32, ...):
  (i)   the right side of the gap formula (14) and A, B, Gamma, S_p are finite;
  (ii)  they converge: over the last three steps the increments d_k = |v(R_{k+1}) - v(R_k)| decrease (geometric-mean ratio <= 0.9),
        and the increment per unit of added mass, q_k = d_k / mass(R_k < |p| <= R_{k+1}), stays bounded (growth factor per step over
        the last two steps <= 1.15, judged for the largest of the six increments; for a single quantity whose increment nearly cancels
        or changes sign along the sequence, such as B for the pure states, this growth factor is ill-conditioned: it is printed and the
        cases above 1.15 are listed, but it is not judged).  For the pure states H2, whose approximants differ everywhere and not only
        in the tail, the added mass is replaced by the total-variation distance between successive Husimi functions;
  (iii) the limit does not depend on the sequence (sharp cut of the mixing measure, Gaussian damping, cut of Q itself);
  (iv)  the inequalities of Propositions 25 and 27 and of the split by the information (as in ft1_jsplit_check.py) hold on these states.
Power check (deliberately wrong versions, which must be flagged as divergent by the same criterion):
  W1  the first moment E|Y|;      W2  the absolute flux integral  int |s_z| |y_p varrho + sigma^2 d_p varrho| dy  of Eq. (6)
      (W2 on H1 and H2 only: for H3 it converges, see the comment in main).
usage:  python3 fv_noq1_check.py [--quick] [--out DIR]"""
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qgap as Q, ffcore as C

QUICK = 'quick' in sys.argv or '--quick' in sys.argv
OUT = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)
TAU = 1.0 / 13
RIGHT = ('A', 'B', 'Gamma', 'Sp', 'IsF', 'sJg')
WRONG = ('M1', 'W2')


def Lw(x): return np.log(1 / (TAU * x)) / (1 - TAU) + 1
def Lh(x): return np.log(1 / (TAU * x)) / (1 - TAU)


# --- fields varrho and F on a grid ---------------------------------------------------------------------------------
def fields_from_P(g, m, sig, hb):
    """m: masses of a mixture of coherent states at the grid nodes (sum 1).  Exact closed forms (W level)."""
    eta = hb / (2 * sig ** 2)
    T, w, v = sig ** 2 * (1 + eta), eta / (1 + eta), eta * sig ** 2 / (1 + eta)
    ker = np.exp(-0.5 * T * (g.KZ ** 2 + g.KP ** 2))
    rho = np.fft.ifft2(np.fft.fft2(m / g.dA) * ker).real
    c = np.fft.ifft2(np.fft.fft2(m / g.dA * np.exp(1j * (1 - w) * g.Z)) * ker)
    F = np.exp(-v / 2) * np.imag(np.exp(1j * w * g.Z) * c)
    return rho, F


def husimi_from_P(g, m, hb):
    return np.fft.ifft2(np.fft.fft2(m / g.dA) * np.exp(-0.5 * hb * (g.KZ ** 2 + g.KP ** 2))).real


def fields_from_Q(g, Qd, sig, hb):
    """Qd: any probability density on the grid, read as a Husimi function.  Husimi representation (Lemma 22)."""
    P = C.params(sig, hb)
    rho = np.fft.ifft2(np.fft.fft2(Qd) * np.exp(-0.5 * P['st2'] * (g.KZ ** 2 + g.KP ** 2))).real
    c = np.fft.ifft2(np.fft.fft2(Qd) * np.exp(-0.5 * P['st2'] * ((g.KZ + P['kappa']) ** 2 + g.KP ** 2)))
    F = np.exp(P['eps']) * np.imag(np.exp(1j * g.Z) * c)
    return rho, F


def evaluate(g, rho, F, sig, hb, full=False):
    t = C.ff_from_fields(g, rho, F, sig, hb, tau=TAU, full='noG' if full else False)
    mask = rho > 1e-13 * rho.max()
    safe = np.where(mask, rho, 1.0)
    sz = np.where(mask, g.dzf(rho) / safe, 0.0)
    dp = np.where(mask, g.dpf(rho), 0.0)
    out = dict(A=t['A'], B=t['B'], J=t['J'], Gamma=t['Gamma'], Sp=t['Sp'], sJg=t['sJg_Q'], IsF=1.5 * t['A'] + 0.5 * t['B'] - t['sJg_Q'],
               M1=g.integ(np.where(mask, rho, 0.0) * np.hypot(g.Z, g.P)), W2=g.integ(np.abs(sz) * np.abs(g.P * np.where(mask, rho, 0.0) + sig ** 2 * dp)),
               mass=g.integ(rho), g_Q=t['g_Q'], rel=abs(t['E2'] + t['Rprime'] + t['N_Moyal']) / t['Gamma'])
    if full:
        chi, eta, eps, a, th0 = t['kappa'], t['eta'], t['eps'], t['a'], t['th0']
        J, Gam, Sp = t['J'], t['Gamma'], t['Sp']
        Jt, eE = J / chi, np.exp(eps)
        xi_b, h_b = chi * np.sqrt(Jt * Lw(Jt)), np.sqrt(Jt * Lh(Jt))
        tail = C.omega(th0) + a * np.exp(th0 ** 2 / 2) * np.sqrt(1 + th0 ** 2)
        rhs_E = (sig / 2) * np.sqrt(2.5 * Gam) * xi_b
        rhs_R = sig ** 2 * (eE * chi ** 1.5 * np.sqrt(J) / np.sqrt(6) + J / 4)
        rhs_N = eE * eta ** 2 * chi ** 1.5 / 6 * sig * h_b * (np.sqrt(2.5 * Gam / chi) + tail)
        rem = t['E2'] + t['Rprime'] + t['N_Moyal']
        out.update(r_new=abs(rem) / ((1 + sig ** 2 / 2) * rhs_E + rhs_R + rhs_N), r_Xi=t['Xi2'] / xi_b ** 2, r_Sp=Sp / (2.5 * Gam),
                   r_h=t['h2'] / h_b ** 2, r_E2=abs(t['E2']) / rhs_E, r_Rp=abs(t['Rprime']) / (rhs_R + sig ** 2 * abs(t['E2']) / 2),
                   r_N=abs(t['N_Moyal']) / rhs_N, w_Sp=Sp / Gam, w_h=t['h2'] / (t['Ip'] / chi / 4))
    return out


def grid_for(R, dz, Lz, margin):
    npts = 16
    while npts * dz / 2 < R + margin:
        npts *= 2
    return Q.Grid((int(round(2 * Lz / dz)), npts), Lz, npts * dz / 2, offset=0.0)


# --- H1: heavy-tailed mixtures of coherent states --------------------------------------------------------------------
def ridge_masses(g, R, tail, ripple, mode='sharp', za=1.5, b=1.0):
    p = g.p
    dens = 1 / (1 + p ** 2) if tail == 'cauchy' else (1 + 2 * p ** 2) ** -0.75
    wgt = dens * (np.abs(p) <= R) if mode == 'sharp' else dens * np.exp(-p ** 2 / (2 * R ** 2)) * (np.abs(p) <= g.Lp - 8)
    zc = za * np.tanh(p / b) + (0.5 * np.cos(2 * p) if ripple else 0.0)
    m = np.zeros((g.n1, g.n2))
    x = (zc + g.Lz) / g.dz
    i0 = np.floor(x).astype(int)
    fr = x - i0
    j = np.arange(g.n2)
    m[i0, j] += (1 - fr) * wgt
    m[i0 + 1, j] += fr * wgt
    return m / m.sum(), dens


def verdict(vals, shells, key):
    """Two numbers for the last three steps of a sequence (each step doubles the cut-off):
       dec = geometric mean of the ratio of successive increments d_k = |v_{k+1} - v_k|      (convergent: clearly below 1)
       rho = growth factor per step of q_k = d_k / (added mass), geometric mean over the last two steps
             (bounded increment per added mass: rho close to 1 or below; divergent: rho well above 1).
       q_k need not be monotone at small cut-offs (for the pure states two effects of opposite sign compete there),
       so only the last steps are used."""
    v = np.array([r[key] for r in vals])
    d = np.abs(np.diff(v))
    q = d / np.array(shells)
    if d[-3:].max() < 1e-6 * max(1.0, abs(v[-1])):           # constant up to rounding (a quantity that vanishes by symmetry)
        return 0.0, 0.0, q
    dec = float((d[-1] / d[-4]) ** (1.0 / 3))
    rho = float((q[-1] / q[-3]) ** 0.5)
    return dec, rho, q


def run_sequence(name, Rs, shells, vals, show=True):
    V = {k: verdict(vals, shells, k) for k in RIGHT + WRONG}
    fin = all(np.isfinite(r[k]) for r in vals for k in RIGHT)
    if show:
        print('  %s' % name)
        print('    R      added mass  | A          B          Gamma      S_p        int sbar F   sigma J g_Q | W1: E|Y|    W2: abs. flux')
        for i, (R, r) in enumerate(zip(Rs, vals)):
            print('    %-6g %-10.3e  | %.7f  %.7f  %.7f  %.7f  %+.7f   %.7f   | %-10.4f  %-10.4f' % (
                R, shells[i - 1] if i else float('nan'), r['A'], r['B'], r['Gamma'], r['Sp'], r['IsF'], r['sJg'], r['M1'], r['W2']))
        for k, lab in (('sJg', 'sigma J g_Q'), ('M1', 'W1 = E|Y|')):
            print('    increment of %-11s per added mass, step by step:  ' % lab + '  '.join('%.4g' % x for x in V[k][2]))
        print('    ratio of successive increments (last three steps):   ' + '  '.join('%s %.2f' % (k, V[k][0]) for k in RIGHT)
              + '   | wrong versions:  ' + '  '.join('%s %.2f' % (k, V[k][0]) for k in WRONG))
        print('    growth per step of the increment per added mass:     ' + '  '.join('%s %.2f' % (k, V[k][1]) for k in RIGHT)
              + '   | wrong versions:  ' + '  '.join('%s %.2f' % (k, V[k][1]) for k in WRONG))
    # the six right quantities together: the largest increment per added mass at each step, and its growth over the last two steps
    jq = np.max([V[k][2] for k in RIGHT], axis=0)
    joint = float((jq[-1] / jq[-3]) ** 0.5)
    if show:
        print('    the same for the largest of the six increments:      %.2f' % joint)
    return dict(name=name, R=list(Rs), dec={k: V[k][0] for k in V}, rho={k: V[k][1] for k in V}, rho_joint=joint, finite=bool(fin), last=vals[-1], first=vals[0])


def H1(sig, eta, tail, ripple, Rs):
    hb = 2 * eta * sig ** 2
    dz = sig / 4
    vals, masses = [], []
    for R in Rs:
        g = grid_for(R, dz, 4.8, 12.0)
        m, dens = ridge_masses(g, R, tail, ripple)
        rho, F = fields_from_P(g, m, sig, hb)
        vals.append(evaluate(g, rho, F, sig, hb, full=(R == Rs[-1])))
        masses.append(float((dens * (np.abs(g.p) <= R)).sum()))
    tot = masses[-1]
    shells = [(masses[i + 1] - masses[i]) / tot for i in range(len(Rs) - 1)]
    return run_sequence('H1 %s tail, %s, sigma = %g, eta = %g' % (tail, 'tanh curve + ripple' if ripple else 'tanh curve', sig, eta), Rs, shells, vals)


def H1_sequences(sig, eta, tail, Rs):
    """(iii) the same limit along three different sequences"""
    hb = 2 * eta * sig ** 2
    rows = []
    for R in Rs:
        g = grid_for(4 * R, sig / 4, 4.8, 12.0)
        out = {}
        m, dens = ridge_masses(g, R, tail, True)
        out['sharp'] = evaluate(g, *fields_from_P(g, m, sig, hb), sig, hb)
        m2, _ = ridge_masses(g, R, tail, True, mode='smooth')
        out['damped'] = evaluate(g, *fields_from_P(g, m2, sig, hb), sig, hb)
        mfull, _ = ridge_masses(g, 4 * R, tail, True)
        Qd = husimi_from_P(g, mfull, hb) * (np.abs(g.P) <= R)
        Qd = np.maximum(Qd, 0.0); Qd /= g.integ(Qd)
        out['Q cut'] = evaluate(g, *fields_from_Q(g, Qd, sig, hb), sig, hb)
        # cross-check of the two ways of computing F on the same state
        rho1, F1 = fields_from_P(g, m, sig, hb)
        rho2, F2 = fields_from_Q(g, husimi_from_P(g, m, hb), sig, hb)
        out['Frep'] = float(np.abs(F1 - F2).max() / np.abs(F1).max())
        tailm = 1 - float((dens * (np.abs(g.p) <= R)).sum() / dens.sum())
        rows.append((R, tailm, out))
    print('  H1 %s tail, tanh curve + ripple, sigma = %g, eta = %g: three sequences at the same cut-off R' % (tail, sig, eta))
    print('    R      mass beyond R (of 4R) | max over A, B, Gamma, S_p, int sbar F of |sharp - damped|   |sharp - Q cut|   | F: W level vs Husimi representation')
    res = []
    for R, tm, o in rows:
        d1 = max(abs(o['sharp'][k] - o['damped'][k]) for k in RIGHT)
        d2 = max(abs(o['sharp'][k] - o['Q cut'][k]) for k in RIGHT)
        print('    %-6g %-10.3e            | %-10.3e                                                  %-10.3e        | %.1e' % (R, tm, d1, d2, o['Frep']))
        res.append(dict(R=R, tail=tm, d_damped=d1, d_Qcut=d2, Frep=o['Frep']))
    return res


# --- H2: pure states ------------------------------------------------------------------------------------------------
def gabor_Q(g, psi, zp, hb):
    """Husimi function of the wave function psi (on the fine grid zp, periodic box of length 2 pi hbar / dp) on the grid g."""
    M = len(zp)
    dzp = zp[1] - zp[0]
    assert M == g.n2 and abs(2 * np.pi * hb / (M * dzp) - g.dp) < 1e-9 * g.dp
    Qd = np.empty((g.n1, g.n2))
    for i, z in enumerate(g.z):
        a = np.fft.fft(psi * np.exp(-(zp - z) ** 2 / (2 * hb))) * dzp
        Qd[i] = np.fft.fftshift(np.abs(a) ** 2)
    Qd /= (2 * np.pi * hb) * np.sqrt(np.pi * hb)
    return Qd


def H2(sig, eta, kind, Rs):
    hb = 2 * eta * sig ** 2
    dz = sig / 4
    npp = 16
    while npp * dz / 2 < 4.2 * Rs[-1] + 12:
        npp *= 2
    g = Q.Grid((int(round(2 * 4.8 / dz)), npp), 4.8, npp * dz / 2, offset=0.0)
    Lbox = 2 * np.pi * hb / g.dp
    zp = -Lbox / 2 + (np.arange(npp) + 0.5) * Lbox / npp
    chirp = np.exp(1j * zp ** 2 / (2 * hb))                 # a quadratic phase: shears the state along p -> p + z, so nothing vanishes by symmetry
    psi0 = ((zp >= -0.6) & (zp <= 1.2)) * chirp if kind == 'box' else np.abs(zp - 0.2) ** -0.25 * np.exp(-4 * zp ** 2) * chirp
    k = 2 * np.pi * np.fft.fftfreq(npp, d=zp[1] - zp[0])
    ph = np.fft.fft(psi0)
    pk = hb * k
    vals, shells, Qprev = [], [], None
    for R in Rs:
        psi = np.fft.ifft(ph * np.exp(-pk ** 2 / (2 * R ** 2)))
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2) * (zp[1] - zp[0]))
        Qd = gabor_Q(g, psi, zp, hb)
        rho, F = fields_from_Q(g, Qd, sig, hb)
        r = evaluate(g, rho, F, sig, hb, full=(R == Rs[-1]))
        r['Qmass'] = g.integ(Qd)
        r['var_z'] = float(np.sum(zp ** 2 * np.abs(psi) ** 2) * (zp[1] - zp[0]))
        vals.append(r)
        # the damping changes the whole wave function, not only its tail: the distance between successive states is measured
        # by the total-variation distance of their Husimi functions (for H1 and H3 this is the added mass, up to a factor <= 1)
        if Qprev is not None:
            shells.append(0.5 * g.integ(np.abs(Qd - Qprev)))
        Qprev = Qd
    out = run_sequence('H2 pure state (%s), momentum damped by exp(-p^2/2R^2), sigma = %g, eta = %g, hbar = %g' % (
        'box wave function on [-0.6, 1.2], chirped' if kind == 'box' else '|z - 0.2|^-1/4 exp(-4 z^2), chirped', sig, eta, hb), Rs, shells, vals)
    out['Qmass'] = vals[-1]['Qmass']; out['var_z'] = vals[-1]['var_z']
    print('    (mass of the computed Husimi function %.6f; position variance %.4f <= pi^2)' % (out['Qmass'], out['var_z']))
    return out


# --- H3: number states with weights ~ 1/(n ln^2 n) ---------------------------------------------------------------------
def H3(sig, eta, Ns):
    from scipy.stats import poisson
    hb = 2 * eta * sig ** 2
    dz = sig / 4
    vals, masses = [], []
    n_all = np.arange(2, Ns[-1] + 1)
    w_all = 1 / (n_all * np.log(n_all) ** 2)
    for N in Ns:
        rmax = np.sqrt(2 * hb * N) + 12 * np.sqrt(hb) + 6 * sig + 1.2
        npts = 64
        while npts * dz / 2 < rmax:
            npts *= 2
        g = Q.Grid((npts, npts), npts * dz / 2, npts * dz / 2, offset=0.5)
        r = np.linspace(0, rmax, 6000)
        u = r ** 2 / (2 * hb)
        sel = n_all <= N
        tab = np.zeros_like(r)
        for i0 in range(0, sel.sum(), 512):
            nn = n_all[sel][i0:i0 + 512]
            tab += (w_all[sel][i0:i0 + 512][:, None] * poisson.pmf(nn[:, None], u[None, :])).sum(0)
        Qd = np.interp(np.hypot(g.Z - 1.0, g.P - 0.5), r, tab, right=0.0)      # centred at (1, 0.5), so nothing vanishes by symmetry
        Qd /= g.integ(Qd)
        rho, F = fields_from_Q(g, Qd, sig, hb)
        e = evaluate(g, rho, F, sig, hb)
        e['var_z'] = g.integ(Qd * (g.Z - 1.0) ** 2) - hb / 2
        vals.append(e)
        masses.append(float(w_all[sel].sum()))
    shells = [(masses[i + 1] - masses[i]) / masses[-1] for i in range(len(Ns) - 1)]
    out = run_sequence('H3 number states with weights ~ 1/(n ln^2 n), n <= N (the column R is N), sigma = %g, eta = %g' % (sig, eta), Ns, shells, vals)
    print('    position variance of the truncations: ' + ', '.join('%.2f' % v['var_z'] for v in vals) + '   (diverges: (H2) fails for this state)')
    out['var_z'] = [float(v['var_z']) for v in vals]
    return out


def main():
    t0 = time.time()
    res = dict(H1=[], H1_seq=[], H2=[], H3=[])
    sig = 0.3
    Rs = [8, 16, 32, 64, 128, 256] if QUICK else [8, 16, 32, 64, 128, 256, 512, 1024]
    print('Part 1 (H1): mixtures of coherent states with a heavy-tailed momentum; sharp cut of the mixing measure at |p| <= R')
    cases = [(0.5, 'cauchy', True), (0.5, 'student', True)] if QUICK else [(eta, tail, rip) for eta in (0.001, 0.25, 0.5) for tail in ('cauchy', 'student') for rip in (False, True)]
    for eta, tail, rip in cases:
        res['H1'].append(H1(sig, eta, tail, rip, Rs)); sys.stdout.flush()
    if not QUICK:
        res['H1'].append(H1(0.1, 0.5, 'cauchy', True, [8, 16, 32, 64, 128])); sys.stdout.flush()
    print('Part 2 (H1): independence of the approximating sequence')
    for tail in (('cauchy',) if QUICK else ('cauchy', 'student')):
        res['H1_seq'].append(H1_sequences(sig, 0.5, tail, [16, 64] if QUICK else [16, 64, 256])); sys.stdout.flush()
    print('Part 3 (H2): pure states without a finite first moment')
    for kind in (('box',) if QUICK else ('box', 'root')):
        for eta in ((0.5,) if QUICK else (0.25, 0.5)):
            res['H2'].append(H2(sig, eta, kind, [4, 8, 16, 32, 64, 128] if QUICK else [4, 8, 16, 32, 64, 128, 256])); sys.stdout.flush()
    print('Part 4 (H3): the mixture of number states with weights ~ 1/(n ln^2 n)   [(H2) fails: a test of Lemma C2 only]')
    res['H3'].append(H3(sig, 0.5, [16, 32, 64, 128, 256, 512] if QUICK else [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]))

    # --- verdicts ------------------------------------------------------------------------------------------------------
    seqs = res['H1'] + res['H2'] + res['H3']
    ok_fin = all(s['finite'] for s in seqs)
    # W1 diverges for every family; W2 diverges for H1 and H2 (for the rotationally symmetric H3 the flux integral of Eq. (6)
    # converges absolutely although the first moment is infinite, in agreement with Lemma 1, which needs no first moment)
    wrong = [(s, 'M1') for s in seqs] + [(s, 'W2') for s in res['H1'] + res['H2']]
    dec_right = max(s['dec'][k] for s in seqs for k in RIGHT)
    rho_right = max(s['rho_joint'] for s in seqs)
    rho_each = max(s['rho'][k] for s in seqs for k in RIGHT)
    dec_wrong = min(s['dec'][k] for s, k in wrong)
    rho_wrong = min(s['rho'][k] for s, k in wrong)
    ok_conv = dec_right <= 0.9 and rho_right <= 1.15
    ok_power = dec_wrong >= 0.97 and rho_wrong >= 1.3
    ineq = ('r_new', 'r_Xi', 'r_Sp', 'r_h', 'r_E2', 'r_Rp', 'r_N')
    full = [s for s in res['H1'] + res['H2'] if 'r_new' in s['last']]
    mx = {k: max(s['last'][k] for s in full) for k in ineq + ('w_Sp', 'w_h')}
    ok_ineq = all(mx[k] <= 1 + 1e-9 for k in ineq)
    seq_ok = all(r['d_damped'] <= 3 * r['tail'] and r['d_Qcut'] <= 3 * r['tail'] and r['Frep'] < 1e-9 for s in res['H1_seq'] for r in s)
    dec = all(s[-1]['d_damped'] < s[0]['d_damped'] and s[-1]['d_Qcut'] < s[0]['d_Qcut'] for s in res['H1_seq'])
    print('Summary')
    print('  (i)   finite on all %d sequences: %s' % (len(seqs), ok_fin))
    print('  (ii)  right quantities, largest values over all sequences: ratio of successive increments %.3f (convergent: <= 0.9);' % dec_right)
    print('        growth per step of the largest of the six increments per added mass %.3f (bounded: <= 1.15)   %s' % (rho_right, 'ok' if ok_conv else 'FAILED'))
    off = sorted({(k, s['name'].split(',')[0]) for s in seqs for k in RIGHT if s['rho'][k] > 1.15})
    print('        quantity by quantity the largest growth is %.3f; above 1.15: %s' % (rho_each, '; '.join('%s of %s' % o for o in off) if off else 'none'))
    if off:
        print('        (there the increment of that quantity is much smaller than the others, or it changed sign at a smaller cut-off and its')
        print('         increment per added mass is still levelling off; see the tables)')
    print('        power check, wrong versions (W1 on all families, W2 on H1 and H2), smallest values: ratio of successive increments %.3f (not convergent: >= 0.97);' % dec_wrong)
    print('        growth per step of the increment per added mass %.3f (unbounded: >= 1.3)   %s' % (rho_wrong, 'ok' if ok_power else 'NO POWER'))
    print('  (iii) the three sequences differ by at most 3 x (mass beyond R), and the difference decreases with R: %s' % (seq_ok and dec))
    print('  (iv)  inequalities on the states without a finite first moment (largest left/right over %d states):  ' % len(full) + '  '.join('%s %.4f' % (k, mx[k]) for k in ineq)
          + '   %s' % ('ok' if ok_ineq else 'VIOLATED'))
    print('        for comparison, two false inequalities on the same states:  S_p <= Gamma: %.3f    ||h||^2 <= I~_p/4: %.3f' % (mx['w_Sp'], mx['w_h']))
    print('        largest |sigma J g_Q - Gamma| / Gamma: %.4f;  g_Q between %.4f and %.4f' % (max(s['last']['rel'] for s in seqs), min(s['last']['g_Q'] for s in seqs), max(s['last']['g_Q'] for s in seqs)))
    ok = ok_fin and ok_conv and ok_power and ok_ineq and seq_ok and dec
    res['summary'] = dict(dec_right=dec_right, rho_right=rho_right, rho_each=rho_each, dec_wrong=dec_wrong, rho_wrong=rho_wrong, max_ratios=mx, ok=bool(ok))
    json.dump(res, open(os.path.join(OUT, 'fv_noq1_check%s.json' % ('_quick' if QUICK else '')), 'w'), indent=1, default=float)
    print('done in %.0f s' % (time.time() - t0))
    print('FV NOQ1 CHECK: ALL PASS' if ok else 'FV NOQ1 CHECK: FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
