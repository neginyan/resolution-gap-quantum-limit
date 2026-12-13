"""Stage FT: the evaluator ft_state.gap against a direct evaluation from the definition of the gap (numerical evidence).
Direct evaluation: the P function on a grid, W = f * N_{hbar/2}, varrho = W * N_{sigma^2}, the Moyal flux of the pendulum and the critical rate R
(src/blurred/qgap.py: FFT on a periodic box; no phase average, no closed form, no gap formula).  g_Q = (1 - R)/sigma.
Wrong versions of the evaluator (must disagree): the force at the centre of the coherent state instead of the conditional mean ('endpoint': the
classical flux at the width tau), the point score instead of the box score ('nobox'), the factor e^{-v/2} dropped ('noexp').
usage: python3 ft_bruteforce.py [--out DIR]"""
import os, sys, json
import numpy as np
from mpmath import mp, mpf, sqrt as msqrt
HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (os.path.join(HERE, '..', 'blurred'), os.path.join(HERE, '..', '..', 'fs', 'repo', 'src', 'blurred')):
    if os.path.exists(os.path.join(cand, 'qgap.py')):
        sys.path.insert(0, cand); break
sys.path.insert(0, HERE)
import qgap as Q
import ft_state as S
import u9_state as U

OUT = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)
mp.dps = 40
CASES = [  # sigma, eta, L0, r, k, tilted wave numbers?
    (0.05, 1.0, 0.60, 0.25, 22.0, True),
    (0.05, 1.0, 0.60, 0.25, 22.0, False),
    (0.04, 1.0, 0.55, 0.15, 30.0, True),
    (0.05, 0.5, 0.60, 0.25, 26.0, True),
    (0.05, 0.25, 0.60, 0.20, 28.0, False),
    (0.06, 0.1, 0.60, 0.25, 24.0, True),
]


def direct(sig, eta, L0, r, kz, kp, n=None, L=None):
    hb = 2 * eta * sig ** 2
    L = L or 9.0 * np.sqrt(L0 ** 2 + sig ** 2 * (1 + eta))
    n = n or int(np.ceil(2 * L / (sig / 4.0) / 16.0)) * 16
    G = Q.Grid(n, L, L)
    f = np.exp(-(G.Z ** 2 + G.P ** 2) / (2 * L0 ** 2)) * (1 + np.exp(-G.Z ** 2 / (2 * r ** 2)) * np.cos(kz * G.Z + kp * G.P))
    f /= G.integ(f)
    W = G.blur(f, hb / 2)
    O = Q.Observer(G, W, sig, hb)
    O.form = 'score'
    gs = (1 - O.R('top', True)) / sig
    O.form = 'log'
    gl = (1 - O.R('top', True)) / sig
    gW = (1 - O.R('top', False)) / sig
    return dict(g=gs, g_log=gl, gW=gW, J=O.J, A=O.A, B=O.B, n=n)


rows, ok = [], True
print(' sigma eta   L0   r    k   tilt | n    | J (direct)   rel.diff | g_Q direct (score form / log form)   g_Q evaluator   rel.diff | wrong versions, rel.diff: endpoint  nobox     noexp')
for (sig, eta, L0, r, k, tilt) in CASES:
    tau = sig * np.sqrt(1 + eta)
    kz, kp = (float(x) for x in U.tilted(mpf(tau), mpf(L0), mpf(r), mpf(k), tilt))
    d = direct(sig, eta, L0, r, kz, kp)
    e = S.gap(sig, eta, L0, r, kz, kp, 1, min_phase=20)
    ge = float(e['g']); rd = abs(d['g'] / ge - 1); rj = abs(d['J'] / float(e['J']) - 1)
    wr = {w: abs(float(S.gap(sig, eta, L0, r, kz, kp, 1, wrong=w, min_phase=20)['g']) / d['g'] - 1) for w in ('endpoint', 'nobox', 'noexp')}
    good = rd < 2e-7 and rj < 1e-8 and abs(d['g_log'] / d['g'] - 1) < 1e-6 and all(v > 20 * max(rd, 1e-9) for v in wr.values())
    ok &= good
    rows.append(dict(sigma=sig, eta=eta, L0=L0, r=r, k=k, tilt=tilt, direct=d, evaluator=ge, rel=rd, relJ=rj, wrong=wr, phase_err=float(e['phase_err']), eps0=float(e['eps0']), ok=bool(good)))
    print(' %-5g %-5g %-4g %-4g %-3g %-5s| %-4d | %.8e  %.1e  | %.10f / %.10f   %.10f   %.1e | %.1e  %.1e  %.1e   %s' % (
        sig, eta, L0, r, k, tilt, d['n'], d['J'], rj, d['g'], d['g_log'], ge, rd, wr['endpoint'], wr['nobox'], wr['noexp'], 'ok' if good else 'FAILED'))
    sys.stdout.flush()
json.dump(rows, open(os.path.join(OUT, 'ft_bruteforce.json'), 'w'), indent=1)
print('largest relative difference between the evaluator and the direct evaluation: %.1e;  phase-average error exp(-q_p^2 T/2) <= %.1e' % (max(r['rel'] for r in rows), max(r['phase_err'] for r in rows)))
print('FT BRUTEFORCE: PASS' if ok else 'FT BRUTEFORCE: FAILED')
sys.exit(0 if ok else 1)
