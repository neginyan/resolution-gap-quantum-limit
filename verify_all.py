"""Runs every computer-assisted proof and every numerical check of the paper, and reports pass/fail per item.

    python3 verify_all.py            # quick version: all interval-arithmetic certificates + shortened numerical checks (a few minutes)
    python3 verify_all.py --full     # full version: all numerical checks at the sizes reported in the paper (several hours)
    python3 verify_all.py --only husimi_scale   # only the jobs whose directory is src/husimi_scale (likewise: blurred, zeros)

Each job runs in its own directory under src/, writes its log to results/ (quick: results/quick/, full: results/full/),
and passes if its output contains the stated success line and none of the failure markers.
The scripts in src/ are unchanged copies of the scripts used to produce the numbers of the paper (except this file); their file names
carry the labels of the working stages.  Theorem, lemma, table and section numbers below are those of the paper.
src/husimi_scale/u9_bound.py, u9_params.py and u9_state.py are unchanged copies from the repository of the companion paper
"The order of the strain maximum decides how closely Gaussian coarse-graining can approach the maximal strain rate" (Ref. [O]).
"""
import os
import subprocess
import sys
import time

FULL = '--full' in sys.argv
ONLY = sys.argv[sys.argv.index('--only') + 1] if '--only' in sys.argv else None
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results', 'full' if FULL else 'quick')
os.makedirs(OUT, exist_ok=True)
Q = [] if FULL else ['--quick']
BAD = ['FAILED', 'FAIL ', 'CHECK FAILED', 'Traceback']

# (paper item, directory, command, success line, log name, quick?)
JOBS = [
    # --- interval-arithmetic certificates (always run) ---------------------------------------------------------------------------
    ('Prop 20, Sec V: c_X and the shared constants of Sec V (the module also checks a threshold argument not used in the paper)', 'blurred',
     ['run_all.py', '--sections', 'constants', '--out', os.path.join(OUT, 'blurred')], '[constants] ALL CLAIMS HOLD', 'blurred_constants.log', True),
    ('Thm 35 (Z_1), Thm 41 (C_D), Thm 8 / Table IV (pure states), Cor 58', 'husimi_scale', ['fi_constants.py'], 'ALL CLAIMS HOLD', 'fi_constants.log', True),
    ('Thm B1 (c_O, f_O), Lemma 48 (B^ >= 7B/8), Thm 55 (0.01958, 3.4474, P), Cor 53 (eps_0)', 'husimi_scale', ['fk_constants.py'],
     'ALL CLAIMS HOLD', 'fk_constants.log', True),
    ('Thm 36 (psi), Thm 44 (R_4), Thm 45 (b)', 'husimi_scale', ['fm_constants.py'], 'ALL CLAIMS HOLD', 'fm_constants.log', True),
    ('independent recomputation: psi(1) at X = 87/25 (Z_1 <= 4.0362), k_jl, R_4, Thm 45 table rounded up', 'husimi_scale', ['fn_constants.py'],
     'ALL FN CONSTANT CLAIMS HOLD', 'fn_constants.log', True),
    ('Thm 7 / Table III: the split by the information at the Husimi scale (0.0172, 0.0176, beta -> 0)', 'husimi_scale', ['fo_constants.py'],
     'ALL FO CONSTANT CLAIMS HOLD', 'fo_constants.log', True),
    ('Thm 47: the two-shift remainder constants (theta = 2); re-run by the next certificate', 'husimi_scale',
     ['fr_constants_A.py'], 'ALL FR-A CONSTANT CLAIMS HOLD', 'fr_constants_A.log', True),
    ('Thm 5, Cor 6, Table II, Thm 11, Thm 12, Table V: split by the information for eta < 1, sigma_0(eta), (0.0156, 3.60)', 'husimi_scale',
     ['ft_constants_A.py'], 'ALL FT-A CONSTANT CLAIMS HOLD', 'ft_constants_A.log', True),
    ('Thm 9, Table I, Cor 10: mixtures of coherent states with the localized-ripple P function (1.388, 0.35286, constant 1)', 'husimi_scale',
     ['ft_constants_B.py'], 'ALL FT-B CONSTANT CLAIMS HOLD', 'ft_constants_B.log', True),
    # --- numerical checks ----------------------------------------------------------------------------------------------------------
    ('Sec V: identities and bounds for eta < 1 on families of states, wrong versions as power checks', 'blurred',
     ['run_all.py', '--sections', 'verify,classical', '--out', os.path.join(OUT, 'blurred')] + Q, 'violations: none', 'blurred_verify.log', True),
    ('Sec V, Sec XI: the bounds behind the split by the information for eta < 1, families and direct search; wrong versions', 'blurred',
     ['ft1_jsplit_check.py', '--out', os.path.join(OUT, 'ft')] + Q, 'FT1 JSPLIT CHECK: ALL PASS', 'ft1_jsplit_check.log', True),
    ('Lemmas C2, C3, Sec XI: states without a finite first moment (heavy-tailed mixtures, pure states with jumps): convergence along approximants; wrong versions', 'blurred',
     ['fv_noq1_check.py', '--out', os.path.join(OUT, 'fv')] + Q, 'FV NOQ1 CHECK: ALL PASS', 'fv_noq1_check.log', True),
    ('Thm 41, Lemmas 39, 40, 42, 43, Thm 44: expansion and relative remainder on states with q > 0', 'husimi_scale', ['fn_verify.py'] + Q,
     'FN VERIFY: ALL PASS', 'fn_verify.log', True),
    ('App. C: reduction to q > 0 (convergence of the six quantities)', 'husimi_scale', ['fn_limits.py'] + Q,
     'theorem R holds at every step', 'fn_limits.log', True),
    ('Thm 36 attack, remaining question (zeta vs J(1 + ln 1/J))', 'husimi_scale', ['fn_attack.py', os.path.join(OUT, 'fn_attack.json')] + Q,
     'theorem Z\' not broken', 'fn_attack.log', True),
    ('Secs X, XI: states with small strain-deficit form and negative W, deviation |sigma J g_Q/Gamma - 1|/sigma, sigma down to 1e-4', 'husimi_scale',
     ['fn_corner.py', os.path.join(OUT, 'fn_corner.json')] + Q, 'engine validated', 'fn_corner.log', True),
    ('Sec IX.A: S_p <= (5/2) Gamma and Thm 44 with S_p -> (5/2) Gamma, monotonicity of beta_out', 'husimi_scale', ['fo_split.py'] + Q,
     'FO SPLIT: S1, S2 not broken', 'fo_split.log', True),
    ('Lemma 46, Thm 47: two-shift expansion for hbar/2 <= sigma^2 <= hbar against the Wigner function, wrong versions', 'husimi_scale',
     ['fr_expansion_check.py'] + Q, 'FR EXPANSION CHECK: ALL PASS', 'fr_expansion_check.log', True),
    ('Thm 9, Sec XI: the gap evaluation of the localized-ripple mixtures against the definition (Moyal flux, FFT); wrong versions', 'husimi_scale',
     ['ft_bruteforce.py', '--out', os.path.join(OUT, 'ft')], 'FT BRUTEFORCE: PASS', 'ft_bruteforce.log', True),
    ('Sec XI: relative remainder of the localized-ripple mixtures at small widths, eta = 0 ... 1/2, against Table II', 'husimi_scale',
     ['ft1_small_sigma.py', '--out', os.path.join(OUT, 'ft')] + Q, 'FT1 SMALL SIGMA: DONE, ALL BELOW THE CERTIFIED BOUNDS', 'ft1_small_sigma.log', True),
    ('Table I, Sec XI: g_Q of the localized-ripple mixtures, sigma = 1e-4 ... 1e-100; sqrt2 x classical; wrong transplants', 'husimi_scale',
     ['ft2_table.py', '--out', os.path.join(OUT, 'ft')] + Q, 'FT2 TABLE: DONE, ALL CHECKS PASS', 'ft2_table.log', True),
    ('Sec X.C, Sec XI (numerical only): mixtures of squeezed coherent states, strain-deficit ratio against the squeeze', 'husimi_scale',
     ['ft2_squeezed.py', '--out', os.path.join(OUT, 'ft')] + Q, 'FT2 SQUEEZED: DONE', 'ft2_squeezed.log', True),
    ('Thm 35: vortex lattices (hexagonal 3.7704)', 'zeros', ['lattice_limit.py'] + Q, 'LATTICE LIMIT DONE', 'lattice_limit.log', True),
    ('Thm 36 and the remaining question: 1.28 and 1.13 (full run)', 'husimi_scale', ['fm_attack_Z.py', os.path.join(OUT, 'fm_attack_Z.json')] + Q,
     'theorem Z\' not broken', 'fm_attack_Z.log', False),
    ('Sec X.B: the first-order condition is false (ripples), Cor 53 not broken', 'husimi_scale',
     ['fk_attack_w3.py', os.path.join(OUT, 'fk_attack_w3.json')] + Q, 'FK ATTACK W3: DONE', 'fk_attack_w3.log', False),
    ('Sec IX.B: smallest gap of pure states, sigma = 0.1', 'zeros', ['pure_min.py', os.path.join(OUT, 'pure_min_01.jsonl'), '0.02', '0'],
     'pure_min hbar=0.02', 'pure_min_01.log', False),
    ('Sec IX.B: smallest gap of pure states, sigma = 0.05', 'zeros', ['pure_min.py', os.path.join(OUT, 'pure_min_005.jsonl'), '0.005', '0'],
     'pure_min hbar=0.005', 'pure_min_005.log', False),
    ('Sec V: attacks for eta < 1 (full only)', 'blurred', ['run_all.py', '--sections', 'attack', '--out', os.path.join(OUT, 'blurred')],
     'done in', 'blurred_attack.log', False),
]


def main():
    t0 = time.time()
    allok = True
    print('verify_all (%s)' % ('full' if FULL else 'quick'))
    for label, d, cmd, good, log, inquick in JOBS:
        if ONLY and d != ONLY:
            continue
        if not FULL and not inquick:
            print('[skip] %-100s (full only)' % label[:100])
            continue
        t1 = time.time()
        env = dict(os.environ)
        env.pop('PYTHONSAFEPATH', None)       # the scripts import their neighbours from their own folder
        p = subprocess.run([sys.executable, '-W', 'ignore'] + cmd, cwd=os.path.join(HERE, 'src', d), capture_output=True, text=True, env=env)
        text = p.stdout + (('\n[stderr]\n' + p.stderr) if p.stderr.strip() else '')
        with open(os.path.join(OUT, log), 'w') as f:
            f.write(text)
        ok = p.returncode == 0 and good in p.stdout and not any(b in p.stdout for b in BAD)
        allok &= ok
        print('[%s] %-100s %6.0f s   log: results/%s/%s' % ('ok' if ok else 'FAIL', label[:100], time.time() - t1,
                                                             'full' if FULL else 'quick', log), flush=True)
    print('ALL CHECKS PASSED' if allok else 'SOME CHECK FAILED', '  [%.0f s]' % (time.time() - t0))
    sys.exit(0 if allok else 1)


if __name__ == '__main__':
    main()
