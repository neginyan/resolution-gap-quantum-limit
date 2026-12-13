"""run_all.py -- stage FF (route A, eta < 1): every numerical check and every interval-arithmetic constant in one script.

  python3 run_all.py                       # constants + verification on the families + attacks (long: about 2-3 hours)
  python3 run_all.py --quick               # a few minutes: constants, fewer states, short attacks
  python3 run_all.py --sections constants  # only the interval-arithmetic constants of the theorem (seconds)
  python3 run_all.py --sigma 0.3 --eta 0.5 0.9 --sections verify

Sections
  constants  the constants of the quantum theorem for eta = 0, 1/10, 1/4, 1/2, 3/4, 9/10 (interval arithmetic, iv.py of paper L)
  verify     identities ((star), Q-representation, kick formula) and all bounds on the FE families A-E; wrong versions as power checks
  attack     direct maximization of the ratios (left side / right side) over mixtures of Gaussian states and Fock-basis states
  classical  the eta -> 0 by-product: sigma J g >= Gamma - sqrt(2) sigma sqrt(Gamma) - (1/2 + 1/sqrt 6) sigma^2 on classical-like states
Results: JSON in --out; a summary is printed.  eta = 1 (the cut, route B) is refused.
"""
import argparse, json, os, time
import numpy as np
import qgap as Q, families as F, ffcore as C, checks_ff as K, attack as A, constants as CT


def jdump(obj, path):
    def conv(x):
        if isinstance(x, (np.floating, np.integer)): return x.item()
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, tuple): return list(x)
        return str(x)
    json.dump(obj, open(path, 'w'), indent=1, default=conv)


def sec_constants(out):
    r = CT.report()
    jdump(r, os.path.join(out, 'constants.json'))
    print('[constants] %s' % ('ALL CLAIMS HOLD' if r['all_ok'] else 'SOME CLAIM FAILED'))
    return r


def sec_verify(sig, eta, out, quick):
    hb = 2 * eta * sig ** 2
    S = F.all_families(hb, sig)
    if quick:
        S = [s for i, s in enumerate(S) if i % 4 == 0]
    t0 = time.time()
    rows = K.run(hb, sig, S)
    s = K.summarize(rows)
    jdump(dict(summary=s, rows=rows), os.path.join(out, 'verify_s%.3f_e%.3f.json' % (sig, eta)))
    print('[verify] sigma=%.3f eta=%.3f (hbar=%.4f, kappa=%.2f)  %d states, %.0fs' % (sig, eta, hb, s['kappa'], s['n'], time.time() - t0))
    print('   identities: Q-representation %.1e;  (star) vs Moyal flux %.1e;  kick formula %.1e (relative)' % (s['qrep_err'], s['star_err'], s['nm_formula_err']))
    print('   wrong versions: e^eps dropped: error >= %.1e;  kappa -> 1: error >= %.1e;  kick dropped: nonzero on %d states (max %.1e)'
          % (s['wrong_noexp'], s['wrong_kappa1'], *s['wrong_nobox']))
    print('   bounds (left/right, <= 1 means it holds):  R Taylor %.4f | R Wick %.4f | Wick remainder %.4f (Lemma H in L2: %.4f) | h %.4f | G %.4f | kick %.4f (thm form %.4f) | outer %.4f | posterior %.4f'
          % tuple(s[k][0] for k in ('r_R_over_CR', 'r_Rw', 'r_Tw', 'r_H', 'r_h', 'r_G', 'r_N', 'r_N_thm', 'r_out', 'post_ratio')))
    print('   r_R = |R\'_W|/(sigma^2 sqrt J): max %.4f (%s);  C_R = %.3f, naive 0.6455;   FE candidate N3 ratio: max %.4f;  -(E2+R\'+N)/Gamma max %.4f'
          % (s['r_R'][0], s['r_R'][1], s['C_R'], s['r_N3'][0], s['r_tot'][0]))
    print('   violations: %s' % (s['violations'] or 'none'))
    return s


def sec_attack(sig, eta, out, quick):
    hb = 2 * eta * sig ** 2
    res = []
    maxiter = 6 if quick else 40
    keys = ('J', 'r_R', 'r_N', 'r_out') if quick else ('J', 'r_R', 'r_Rw', 'r_N', 'r_h', 'r_h_nolog', 'r_G', 'r_G_noa', 'r_N3', 'r_tot', 'r_out')
    fam = A.Mix(hb, sig, K=3)
    for key in keys:
        t0 = time.time()
        r = A.search(fam, key, maxiter=maxiter, seed=0, polish=100 if quick else 300)
        r.update(family='mix3', sigma=sig, eta=eta, seconds=time.time() - t0)
        res.append(r)
        print('[attack] mix3  sigma=%.2f eta=%.2f %-9s max %.5f (fine grid %.5f)  %d evaluations' % (sig, eta, key, r['value'], r['fine'], r['nev']))
    if not quick:
        fam = A.Fock(hb, sig, N=6, pure=True)
        for key in ('J', 'r_R', 'r_Tw', 'r_N', 'r_G', 'r_out'):
            r = A.search(fam, key, maxiter=25, seed=0)
            r.update(family='fockP6', sigma=sig, eta=eta)
            res.append(r)
            print('[attack] fockP6 sigma=%.2f eta=%.2f %-9s max %.5f (fine grid %.5f)  %d evaluations' % (sig, eta, key, r['value'], r['fine'], r['nev']))
    jdump(res, os.path.join(out, 'attack_s%.3f_e%.3f.json' % (sig, eta)))
    return res


def sec_classical(sig, out, quick):
    """eta -> 0: the observed-point expansion alone gives sigma J g >= Gamma - sqrt2 sigma sqrt(Gamma) - (1/2+1/sqrt6) sigma^2."""
    eta = 1e-3
    hb = 2 * eta * sig ** 2
    fam = A.Mix(hb, sig, K=3)
    r = A.search(fam, 'r_out', maxiter=6 if quick else 40, seed=0, polish=100 if quick else 300)
    # the threshold form (at this sigma only a small threshold is reachable): most negative remainder with Gamma >= 10 sigma^2
    con = lambda t: 1e3 * max(0.0, 10 * sig ** 2 - t['Gamma'])
    fam2 = A.Mix(hb, sig, K=3)
    r2 = A.search(fam2, 'ratio', maxiter=6 if quick else 40, seed=1, polish=100 if quick else 300, constraint=con, sign=-1.0)
    jdump(dict(r_out=r, thr=r2), os.path.join(out, 'classical_s%.3f.json' % sig))
    print('[classical] sigma=%.2f: max (Gamma - sigma J g)/(sqrt2 sigma sqrt(Gamma) + 0.908 sigma^2) = %.4f (<= 1 holds);'
          ' with Gamma >= 10 sigma^2: max -(E2+R\')/Gamma = %.4f at Gamma/sigma^2 = %.1f (the bound allows sqrt(2/10) + 0.0908 = 0.538)'
          % (sig, r['fine'], r2['fine'], r2['terms']['Gamma'] / sig ** 2))
    return r, r2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sigma', type=float, nargs='+', default=[0.3])
    ap.add_argument('--eta', type=float, nargs='+', default=[0.2, 0.5, 0.8, 0.9, 0.95])
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--sections', default='constants,verify,attack,classical')
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for e in a.eta:
        if not 0 < e < 1:
            raise SystemExit('route A needs 0 < eta < 1 (eta = %g refused; the cut eta = 1 is route B)' % e)
    secs = a.sections.split(',')
    etas = a.eta[:2] if a.quick and len(a.eta) > 2 else a.eta
    t0 = time.time()
    if 'constants' in secs:
        sec_constants(a.out)
    for sig in a.sigma:
        for eta in etas:
            if 'verify' in secs:
                sec_verify(sig, eta, a.out, a.quick)
        for eta in (etas[:1] if a.quick else etas):
            if 'attack' in secs:
                sec_attack(sig, eta, a.out, a.quick)
        if 'classical' in secs:
            sec_classical(sig, a.out, a.quick)
    print('done in %.0fs; results in %s/' % (time.time() - t0, a.out))


if __name__ == '__main__':
    main()
