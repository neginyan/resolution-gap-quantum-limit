"""Stage FT, transplant 2 (numerical evidence): the gap of the mixtures of coherent states whose P function is the localized-ripple state of
paper O, at the Husimi scale, from the gap formula with the Moyal flux (ft_state.py; high-precision one-dimensional integrals).

For each sigma: g_Q (with the Moyal correction), the strain-deficit ratio Gamma/(sigma J), the classical gap of the same density f at the width
tau = sqrt2 sigma multiplied by sqrt2, the size of the Moyal correction, and the comparison with the bound 0.3530 of every pure state.
Power check (wrong transplants, which must disagree with g_Q):
    (a) the factor sqrt2 dropped:      g_cl(f; sqrt2 sigma)
    (b) the width left at sigma:       sqrt2 g_cl(f; sigma)        (the same f observed classically at the width sigma)
usage: python3 ft2_table.py [--quick] [--out DIR]"""
import os, sys, json
from mpmath import mp, mpf, sqrt, log, nstr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ft_state as S

QUICK = 'quick' in sys.argv or '--quick' in sys.argv
OUT = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)
PURE = mpf('0.3530')
f = lambda x, n=6: float(nstr(x, n))


def row(sig, kappa):
    q = S.gap_design(sig, 1, kappa)
    d = dict(L0=q['L0'], r=q['r'], kz=q['kz'], kp=q['kp'])
    tau = mpf(sig) * sqrt(2)
    cl = S.gap(tau, 0, d['L0'], d['r'], d['kz'], d['kp'], 1, q_exact=q['qz'])             # the classical observer at the width tau (same f)
    cls = S.gap(mpf(sig), 0, d['L0'], d['r'], d['kz'], d['kp'], 1)                          # the classical observer at the width sigma (same f)
    return dict(sigma=str(sig), kappa=f(kappa, 4), Lam=f(q['Lam']), band=f(q['band']), J=f(q['J']), g=f(q['g'], 10), gsl=f(q['g'] * sqrt(log(1 / mpf(sig)))), main=f(q['main'], 10),
                rem=f(q['rem'], 3), moyal=f(q['moyal'], 3), s2gcl=f(sqrt(2) * cl['g'], 10), diff=f(q['g'] / (sqrt(2) * cl['g']) - 1, 3), rem_cl=f(cl['rem'], 3),
                wrong_a=f(cl['g'] / q['g'], 6), wrong_b=f(sqrt(2) * cls['g'] / q['g'], 6), below=bool(q['g'] < PURE), eps0=f(q['eps0'], 4), _g=q['g'])


def best_kappa(sig):
    """golden-section search of kappa minimizing g_Q (at 25 digits: g_Q and Gamma/(sigma J) have no cancellation at this level)"""
    old = mp.dps; mp.dps = 25
    a, b = mpf('-4'), mpf('0.5'); gr = (sqrt(5) - 1) / 2
    def F(t):
        try:
            return S.gap_design(sig, 1, mp.exp(t), main_only=True)['main']
        except (TypeError, AssertionError):            # no state of this design for this kappa at this width
            return mpf(10)
    c, d = b - gr * (b - a), a + gr * (b - a); fc, fd = F(c), F(d)
    for _ in range(13):
        if fc < fd:
            b, d, fd = d, c, fc; c = b - gr * (b - a); fc = F(c)
        else:
            a, c, fc = c, d, fd; d = a + gr * (b - a); fd = F(d)
    k = mp.exp((a + b) / 2); mp.dps = old
    return +k


rows, ok = [], True
SIGS = ('1e-4', '1e-6', '2.3e-8', '1e-8', '1e-12', '1e-20') if QUICK else ('1e-4', '1e-5', '1e-6', '1e-7', '2.3e-8', '1e-8', '1e-10', '1e-12', '1e-16', '1e-20', '1e-24', '1e-50', '1e-100')
print(' sigma    kappa   Lam     band rho   J_Q        | g_Q            g_Q sqrt(l) | Gamma/(sigma J)  (g_Q - Gamma/(sigma J))/..  Moyal/Gamma | sqrt2 g_cl(sqrt2 sigma)  g_Q/that - 1 | below 0.3530 | wrong (a)  wrong (b)')
for s in SIGS:
    mp.dps = max(50, int(3.2 * abs(mp.log10(mpf(s)))) + 40)
    for kap in ((mpf(1) / 2,) if QUICK else (mpf(1) / 2, mpf(1) / 5, 'best')):
        k = best_kappa(s) if kap == 'best' else kap
        r = row(s, k); r['choice'] = 'best' if kap == 'best' else str(kap)
        rows.append(r)
        good = abs(r['diff']) < 1e-3 * (1 if float(s) > 1e-5 else 1e-2) and abs(r['wrong_a'] - 1) > 0.2 and abs(r['wrong_b'] - 1) > 0.05
        ok &= good
        print(' %-8s %-7.4g %-7.4f %-10.3e %-10.3e | %.10f   %.4f      | %.10f     %-10.2e                  %-10.2e  | %.10f             %-10.2e   | %-5s        | %.4f     %.4f   %s' % (
            s, r['kappa'], r['Lam'], r['band'], r['J'], r['g'], r['gsl'], r['main'], r['rem'], r['moyal'], r['s2gcl'], r['diff'], r['below'], r['wrong_a'], r['wrong_b'], '' if good else 'CHECK'))
        sys.stdout.flush()
# the coarsest sigma with g_Q < 0.3530 (kappa optimized), by bisection on Gamma/(sigma J) (25 digits), then checked with g_Q itself
def crossing(kfun, lo, hi, n):
    mp.dps = 25
    for _ in range(n):
        mid = sqrt(lo * hi)
        if S.gap_design(mid, 1, kfun(mid), main_only=True)['main'] < PURE: lo = mid
        else: hi = mid
    mp.dps = 60
    lo = mpf(nstr(lo * (1 - mpf('2e-3')), 3))
    return lo, kfun(lo), S.gap_design(lo, 1, kfun(lo))['g']


lo, kb, gb = crossing(best_kappa, mpf('3e-8'), mpf('1e-6'), 6 if QUICK else 16)
lo2, _, g2 = crossing(lambda s_: mpf(1) / 2, mpf('1e-8'), mpf('1e-6'), 6 if QUICK else 16)
ok &= (gb < PURE) and (g2 < PURE)
print('numerical crossing of 0.3530:  kappa optimized: g_Q = %s at sigma = %s (kappa = %s);  kappa = 1/2: g_Q = %s at sigma = %s' % (nstr(gb, 6), nstr(lo, 3), nstr(kb, 3), nstr(g2, 6), nstr(lo2, 3)))
for r in rows: r.pop('_g')
json.dump(dict(rows=rows, crossing_best=f(lo, 4), crossing_best_kappa=f(kb, 4), crossing_half=f(lo2, 4)), open(os.path.join(OUT, 'ft2_table%s.json' % ('_quick' if QUICK else '')), 'w'), indent=1)
print('FT2 TABLE: DONE, ALL CHECKS PASS' if ok else 'FT2 TABLE: A CHECK FAILED')
sys.exit(0 if ok else 1)
