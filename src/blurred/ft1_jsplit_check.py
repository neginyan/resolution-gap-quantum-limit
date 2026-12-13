"""Stage FT, transplant 1 (numerical evidence; not part of the proof).
The J-split for eta < 1:  |sigma J g_Q - Gamma| = |E_2 + R'_W + N| <= RHS(Gamma, J; sigma, eta), where (chi = 1/(1-eta), J~ = J/chi)

    RHS = (1 + sigma^2/2) (sigma/2) sqrt(5 Gamma/2) chi sqrt(J~ L(J~))                                  [E_2, Lemma 17 for (Q, sigma~), S_p <= (5/2) Gamma]
        + sigma^2 [ e^eps chi^{3/2} sqrt(J)/sqrt6 + J/4 ]                                                [R'_W, Proposition 22 with I_p <= J]
        + e^eps eta^2 chi^{3/2} (sigma/6) sqrt(J~ L_h(J~)) [ sqrt(5 Gamma/(2 chi)) + omega(theta_0) + a e^{theta_0^2/2} sqrt(1 + theta_0^2) ]   [Moyal, Proposition 24]
    L(x) = ln(1/(tau x))/(1 - tau) + 1,   L_h(x) = ln(1/(tau x))/(1 - tau),   tau = 1/13.

Every ingredient holds for every state at every width, so it can be attacked at widths where a grid computation is possible.
Checked here, on the families A-E of src/blurred (Gaussian, Fock, cat, comb, random pure and mixed states), on random mixtures of Gaussian
states and by a direct search (differential evolution) on mixtures of three Gaussian states:
    r_Xi  = Xi^2 / (chi^2 J~ L(J~))          r_Sp = S_p / ((5/2) Gamma)          r_h = ||h||_2^2 / (J~ L_h(J~))          r_new = |rem| / RHS
Power check (deliberately wrong versions, which must be violated by some state):
    W1  Xi~^2 <= I~_z            (logarithm and +1 dropped)          W2  S_p <= Gamma          W3  ||h||_2^2 <= I~_p/4
usage:  python3 ft1_jsplit_check.py [--quick] [--out DIR]"""
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for cand in (HERE, os.path.join(HERE, '..', 'blurred'), os.path.join(HERE, '..', '..', 'fs', 'repo', 'src', 'blurred')):
    if os.path.exists(os.path.join(cand, 'ffcore.py')):
        sys.path.insert(0, cand); break
import qgap as Q, families as F, ffcore as C, attack as A

TAU = 1.0 / 13
QUICK = 'quick' in sys.argv or '--quick' in sys.argv
OUT = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)


def Lw(x): return np.log(1 / (TAU * x)) / (1 - TAU) + 1
def Lh(x): return np.log(1 / (TAU * x)) / (1 - TAU)


def extra(t):
    """the new ratios from the dictionary of ffcore.ff_from_fields"""
    sig, chi, eta, eps, a, th0 = t['st'] * np.sqrt(t['kappa']), t['kappa'], t['eta'], t['eps'], t['a'], t['th0']
    J, Gam, Sp = t['J'], t['Gamma'], t['Sp']
    Jt, Izt, Ipt = J / chi, t['Iz'] / chi, t['Ip'] / chi
    rem = t['E2'] + t['Rprime'] + t['N_Moyal']
    eE = np.exp(eps)
    xi_b = chi * np.sqrt(Jt * Lw(Jt))
    h_b = np.sqrt(Jt * Lh(Jt))
    c6 = eE * eta ** 2 * chi ** 1.5 / 6
    tail = C.omega(th0) + a * np.exp(th0 ** 2 / 2) * np.sqrt(1 + th0 ** 2)
    rhs_E = (1 + sig ** 2 / 2) * (sig / 2) * np.sqrt(2.5 * Gam) * xi_b
    rhs_R = sig ** 2 * (eE * chi ** 1.5 * np.sqrt(J) / np.sqrt(6) + J / 4)
    rhs_N = c6 * sig * h_b * (np.sqrt(2.5 * Gam / chi) + tail)
    out = dict(rem=rem, rel=abs(rem) / Gam, Jt=Jt, rhs=rhs_E + rhs_R + rhs_N, r_new=abs(rem) / (rhs_E + rhs_R + rhs_N),
               r_Xi=t['Xi2'] / xi_b ** 2, r_XiIz=t['Xi2'] / (chi ** 2 * Izt * Lw(Izt)), r_Sp=Sp / (2.5 * Gam),
               r_E2=abs(t['E2']) / (rhs_E / (1 + sig ** 2 / 2)), r_Rp=abs(t['Rprime']) / (rhs_R + sig ** 2 * abs(t['E2']) / 2),
               w1=t['Xi2'] / (chi ** 2 * Izt), w2=Sp / Gam)
    if 'h2' in t:
        out.update(r_h=t['h2'] / h_b ** 2, w3=t['h2'] / (Ipt / 4), r_N=abs(t['N_Moyal']) / rhs_N if rhs_N > 0 else 0.0)
    return out


class MixX(A.Mix):
    def terms(self, u, full=True, fine=False):
        t = super().terms(u, full=full, fine=fine)
        t.update(extra(t))
        return t


KEYS = ('r_new', 'r_Xi', 'r_XiIz', 'r_Sp', 'r_h', 'r_E2', 'r_Rp', 'r_N', 'rel')
WRONG = ('w1', 'w2', 'w3')


def run_families(sig, eta):
    hb = 2 * eta * sig ** 2
    rows = []
    if eta >= 0.05:
        S = F.all_families(hb, sig)
        if QUICK:
            S = [s for i, s in enumerate(S) if i % 4 == 0]
        for st in S:
            G = F.auto_grid(st, hb, sig)
            t = C.ff_terms(Q.Observer(G, st.W(G), sig, hb), full='noG')
            t.update(extra(t)); t['name'] = st.name
            rows.append(t)
    # random mixtures of Gaussian states (for eta -> 0 these are general mixtures of Gaussian probability densities)
    fam = MixX(hb, sig, K=3)
    rng = np.random.default_rng(1)
    nr, tried = (12 if QUICK else 60), 0
    while sum(r['name'].startswith('mix') for r in rows) < nr and tried < 40 * nr:
        tried += 1
        u = rng.random(fam.dim)
        try:
            t = fam.terms(u, full='noG')
        except ValueError:
            continue
        if not np.isfinite(t['r_new']):
            continue
        t['name'] = 'mix3 random #%d' % tried
        rows.append(t)
    # the same with wide components (variances between about 0.03 and 1): states with smaller information
    tried = 0
    while sum(r['name'].startswith('mix3 wide') for r in rows) < nr and tried < 40 * nr:
        tried += 1
        u = rng.random((fam.K, 6))
        u[:, 3] = 0.75 + 0.25 * u[:, 3]; u[:, 4] = 0.5 + 0.5 * u[:, 4]; u[:, 1] = 0.5 + 0.3 * (u[:, 1] - 0.5); u[:, 2] = 0.5 + 0.3 * (u[:, 2] - 0.5)
        try:
            t = fam.terms(u.ravel(), full='noG')
        except ValueError:
            continue
        if not np.isfinite(t['r_new']):
            continue
        t['name'] = 'mix3 wide #%d' % tried
        rows.append(t)
    return rows


def summarize(rows):
    s = {}
    for k in KEYS + WRONG:
        v = [(float(r[k]), r['name']) for r in rows if k in r and np.isfinite(r[k])]
        s[k] = max(v) if v else (float('nan'), '-')
    s['n'] = len(rows)
    s['J_range'] = (float(min(r['J'] for r in rows)), float(max(r['J'] for r in rows)))
    s['viol'] = [(k, r['name'], float(r[k])) for r in rows for k in ('r_new', 'r_Xi', 'r_XiIz', 'r_Sp', 'r_h', 'r_E2', 'r_Rp', 'r_N') if k in r and np.isfinite(r[k]) and r[k] > 1 + 1e-9]
    return s


def main():
    t0 = time.time()
    res = dict(families={}, attack=[])
    ok = True
    sigs = (0.3,) if QUICK else (0.3, 0.1)
    etas = (0.001, 0.1, 0.25, 0.5)
    print('Part 1: the families.  Ratios left/right (<= 1 means that the inequality holds); maxima over the states')
    print('  sigma  eta    states  J range          | r_new   r_Xi(J)  r_Xi(Iz)  r_Sp    r_h     r_E2    r_Rp    r_N     | max |rem|/Gamma | wrong versions: W1      W2      W3')
    for sig in sigs:
        for eta in etas:
            rows = run_families(sig, eta)
            s = summarize(rows)
            res['families']['s%.3f_e%.3f' % (sig, eta)] = s
            ok &= not s['viol']
            print('  %-6g %-6g %-6d [%.2e, %.3f] | %.4f  %.4f   %.4f    %.4f  %.4f  %.4f  %.4f  %.4f  | %.4f          | %.3f   %.3f   %.3f   %s' % (
                sig, eta, s['n'], s['J_range'][0], s['J_range'][1], *(s[k][0] for k in ('r_new', 'r_Xi', 'r_XiIz', 'r_Sp', 'r_h', 'r_E2', 'r_Rp', 'r_N', 'rel')),
                s['w1'][0], s['w2'][0], s['w3'][0], ('VIOLATION ' + str(s['viol'][:2])) if s['viol'] else ''))
            sys.stdout.flush()
    print('Part 2: direct search on mixtures of three Gaussian states (differential evolution + Powell), sigma = 0.3')
    best_w = {k: 0.0 for k in WRONG}
    for eta in ((0.001, 0.5) if QUICK else etas):
        fam = MixX(2 * eta * 0.3 ** 2, 0.3, K=3)
        keys = ('r_new', 'r_Sp') if QUICK else (('r_new', 'r_Sp', 'w2', 'r_Xi', 'r_h') if eta in (0.001, 0.5) else ('r_new', 'r_Sp', 'w2'))
        for key in keys:
            r = A.search(fam, key, maxiter=4 if QUICK else 12, seed=0, polish=60 if QUICK else 150)
            r.pop('terms', None); r['eta'] = eta
            res['attack'].append(r)
            if key in WRONG:
                best_w[key] = max(best_w[key], r['fine'])
            else:
                ok &= r['fine'] <= 1 + 1e-6
            print('  eta = %-6g %-6s max %.4f (fine grid %.4f)   %d evaluations' % (eta, key, r['value'], r['fine'], r['nev']))
            sys.stdout.flush()
    fam_w = {k: max(s[k][0] for s in res['families'].values()) for k in WRONG}
    det = {k: max(fam_w[k], best_w[k]) for k in WRONG}
    res['wrong_detected'] = det
    print('Power check: the wrong versions are violated (largest left/right found):  W1 %.3f   W2 %.3f   W3 %.3f' % (det['w1'], det['w2'], det['w3']))
    nw = sum(v > 1 for v in det.values())
    ok &= nw >= 2
    json.dump(res, open(os.path.join(OUT, 'ft1_jsplit_check%s.json' % ('_quick' if QUICK else '')), 'w'), indent=1, default=str)
    print('done in %.0f s' % (time.time() - t0))
    print('FT1 JSPLIT CHECK: ALL PASS' if ok else 'FT1 JSPLIT CHECK: FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
