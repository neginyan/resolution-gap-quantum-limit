"""Stage FI: how small can g_Q be for a PURE state at the cut?  Adversarial minimization over squeezed states with m prescribed
zeros (centre, squeezing gamma = g e^{i psi}, zero positions).  Reports the minimizer and checks Theorem P on it:
    Gamma >= max( x(1-s^2)/2 + s^2/2 ,  s^2 (1-x)^2 / (2 E sin^2) ),   |s g_Q - Gamma| <= (s/3) sqrt(2 S_p) + C_4 s^2.
usage: python3 pure_min.py out.jsonl hbar m [seed] [C4]"""
import sys, json, time, numpy as np
from scipy.optimize import differential_evolution, minimize
import cutcore as C, families_fh as F, filib as L

out, hb, m = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
C4 = float(sys.argv[5]) if len(sys.argv) > 5 else 1.4845
sig = np.sqrt(hb / 2)
bounds = [(-1.0, 1.0), (-0.6, 0.6), (0.0, 0.985), (0.0, 2 * np.pi)] + [(0.0, 6.0), (0.0, 2 * np.pi)] * m


def build(u):
    u = np.clip(np.asarray(u, float), [b[0] for b in bounds], [b[1] for b in bounds])
    cz, cp, g, ps = u[:4]
    zs = [(cz + sig * u[4 + 2 * k] * np.cos(u[5 + 2 * k]), cp + sig * u[4 + 2 * k] * np.sin(u[5 + 2 * k])) for k in range(m)]
    return F.zeros_state(hb, zs, centre=(cz, cp), gamma=g * np.exp(1j * ps), name='pure_min')


def val(u, fine=10, full=False):
    try:
        o = L.measure(build(u), fine=fine)
        v = o['g_Q'] if np.isfinite(o['g_Q']) and abs(o['J'] - 1) < 2e-3 else 1e3
    except Exception:
        o, v = None, 1e3
    return (v, o) if full else v


best = [1e3, None]


def obj(u):
    v = val(u)
    if v < best[0]:
        best[0], best[1] = v, np.array(u)
    return v


t0 = time.time()
# start from the best squeezed Gaussian elongated along w (Husimi variance 4 sigma along w), plus random members
x0 = [0.0, 0.0, 1 - hb / (4 * sig), np.pi / 2] + [3.0, 1.0] * m
init = np.array([x0] + [[np.random.default_rng(seed + i).uniform(a, b) for a, b in bounds] for i in range(3 * len(bounds))])
differential_evolution(obj, bounds, popsize=3, maxiter=8, seed=seed, polish=False, tol=1e-9, init=init)
minimize(obj, best[1], method='Nelder-Mead', options=dict(maxfev=80, xatol=1e-4, fatol=1e-6))
v, o = val(best[1], fine=16, full=True)
s2 = sig * sig
x = o['x']
lowG = max(x * (1 - s2) / 2 + s2 / 2, s2 * o['cos'] ** 2 / (2 * o['sin2']))
err = abs(o['sJg_Q'] - o['Gamma'])
errb = sig / 3 * np.sqrt(2 * o['Sp']) + C4 * s2
u = np.clip(best[1], [b[0] for b in bounds], [b[1] for b in bounds])
rec = dict(hbar=hb, sigma=sig, m=m, seed=seed, g_Q=v, Gamma_over_sigma=o['Gamma'] / sig, x_over_sigma=x / sig, A=o['A'], J=o['J'],
           Gamma_lower=lowG, Gamma=o['Gamma'], err=err, err_bound=errb, u=u.tolist(), seconds=time.time() - t0)
open(out, 'a').write(json.dumps(rec) + '\n')
print('pure_min hbar=%g sigma=%.4f m=%d: min g_Q = %.4f  (Gamma/sigma %.4f, x/sigma %.3f, |gamma| %.3f);  Gamma %.5f >= bound %.5f: %s;  |s g_Q - Gamma| %.2e <= %.2e: %s   %.0fs' % (
    hb, sig, m, v, o['Gamma'] / sig, x / sig, u[2], o['Gamma'], lowG, o['Gamma'] >= lowG, err, errb, err <= errb, time.time() - t0), flush=True)
