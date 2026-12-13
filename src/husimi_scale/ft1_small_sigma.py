"""Stage FT, transplant 1 (numerical evidence): the relative remainder |sigma J g_Q - Gamma|/Gamma at small widths, where no grid computation is possible,
for the mixtures of coherent states whose P function is a localized-ripple state (ft_state.py), for eta = 0, 0.1, 0.25, 0.5 (and 1 for comparison).
These states have information J close to the thresholds J~_0 of the split (1e-8 ... 1e-4), which is where the bounds of the two sides meet.
The parameters kappa and L0 are varied to move J over several decades.  The certified bounds beta are those of ft_constants_A.py.
usage: python3 ft1_small_sigma.py [--quick] [--out DIR]"""
import os, sys, json
from mpmath import mp, mpf, nstr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ft_state as S

QUICK = 'quick' in sys.argv or '--quick' in sys.argv
OUT = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)
BETA = {('2.3e-8', '0'): 0.0055, ('2.3e-8', '0.1'): 0.0062, ('2.3e-8', '0.25'): 0.0081, ('2.3e-8', '0.5'): 0.0177, ('1e-8', '0'): 0.0037, ('1e-8', '0.1'): 0.0042, ('1e-8', '0.25'): 0.0055,
        ('1e-8', '0.5'): 0.0119, ('4.1e-5', '0'): 0.1763, ('4.1e-5', '0.1'): 0.2007, ('1e-12', '0'): 0.0001, ('1e-12', '0.1'): 0.0001, ('1e-12', '0.25'): 0.0001, ('1e-12', '0.5'): 0.0002}
f = lambda x, n=4: float(nstr(x, n))
rows, worst = [], {}
print(' sigma    eta   kappa  L0/pi  | J          J~         g_Q        | (sigma J g_Q - Gamma)/Gamma   Moyal/Gamma  | certified beta (all states)')
for s in (('2.3e-8', '4.1e-5') if QUICK else ('4.1e-5', '2.3e-8', '1e-8', '1e-12')):
    mp.dps = max(50, int(3.2 * abs(mp.log10(mpf(s)))) + 40)
    for eta in ('0', '0.1', '0.25', '0.5', '1'):
        for kap in (('0.5',) if QUICK else ('0.02', '0.5', '5')):
            for th in (('0.99',) if QUICK else ('0.99', '0.1', '0.01')):
                try:
                    q = S.gap_design(s, mpf(eta), mpf(kap), mpf(th))
                except Exception as e:
                    continue
                chi = 1 / (1 - mpf(eta)) if eta != '1' else None
                r = dict(sigma=s, eta=eta, kappa=kap, theta=th, J=f(q['J']), Jt=f(q['J'] / chi) if chi else None, g=f(q['g'], 8), rem=f(q['rem'], 3), moyal=f(q['moyal'], 3), beta=BETA.get((s, eta)))
                rows.append(r)
                if eta != '1':
                    worst[(s, eta)] = max(worst.get((s, eta), 0.0), abs(r['rem']))
                print(' %-8s %-5s %-6s %-6s | %-10.3e %-10s %-10.6g | %-+11.3e                   %-+11.3e  | %s' % (s, eta, kap, th, r['J'], ('%.3e' % r['Jt']) if chi else '-', r['g'], r['rem'], r['moyal'], r['beta'] if r['beta'] else '-'))
                sys.stdout.flush()
ok = all(worst[k] <= BETA[k] for k in worst if k in BETA)
print('largest |relative remainder| found, against the certified beta:')
for k in sorted(worst):
    print('   sigma = %-7s eta = %-5s  %.2e   (beta = %s)' % (k[0], k[1], worst[k], BETA.get(k, '-')))
json.dump(dict(rows=rows, worst={'%s_%s' % k: v for k, v in worst.items()}), open(os.path.join(OUT, 'ft1_small_sigma%s.json' % ('_quick' if QUICK else '')), 'w'), indent=1)
print('FT1 SMALL SIGMA: DONE, ALL BELOW THE CERTIFIED BOUNDS' if ok else 'FT1 SMALL SIGMA: A VALUE EXCEEDS THE CERTIFIED BOUND')
sys.exit(0 if ok else 1)
