"""Stage FI: the zero strength of the INFINITE vortex lattices (numerics).
For zeros on a lattice with one zero per area pi (the critical density), every zero has the same strength and
    4 pi Z  ->  pi / int_cell u^2 ,      u^2(a) = e^{-|a|^2} |a|^2 prod_{k != 0} |1 - a/a_k|^2      (cell = Wigner-Seitz cell).
The product is truncated symmetrically (zeros in a disc of radius L); the value must be stable in L.
Compare with the proved bound 4 pi Z <= 4.0362 (theorem Z) and with stage FH's target 2 (false).
usage: python3 lattice_limit.py [--quick]"""
import sys, numpy as np
import zstrength as Z

quick = '--quick' in sys.argv
vals = {}
for kind in ('hex', 'sq'):
    dc = np.sqrt(np.pi) if kind == 'sq' else np.sqrt(2 * np.pi / np.sqrt(3))
    for L in ((12.0, 25.0) if quick else (12.0, 25.0, 40.0)):
        pts = Z.lattice(kind, dc, L); pts = pts[np.abs(pts) > 1e-9]
        n = 240
        x = (np.arange(n) + 0.5) / n * 2 * dc - dc
        X, Y = np.meshgrid(x, x, indexing='ij'); al = (X + 1j * Y).ravel()
        near = Z.lattice(kind, dc, 2.5 * dc); near = near[np.abs(near) > 1e-9]
        inside = np.all(np.abs(al[:, None]) <= np.abs(al[:, None] - near[None, :]) + 1e-12, axis=1)
        al = al[inside]
        lg = -np.abs(al) ** 2 + 2 * np.log(np.abs(al) + 1e-300)
        for c in np.array_split(pts, 40):
            lg += 2 * np.sum(np.log(np.abs(1 - al[:, None] / c[None, :])), axis=1)
        area = inside.sum() * (x[1] - x[0]) ** 2
        val = np.sum(np.exp(lg)) * (x[1] - x[0]) ** 2
        vals[(kind, L)] = np.pi / val
        print('%-3s lattice, zeros within radius %2.0f (%5d zeros): cell area %.4f (pi = %.4f)   int_cell u^2 = %.5f   4 pi Z = %.4f   Z = %.4f' % (
            kind, L, len(pts), area, np.pi, val, np.pi / val, 0.25 / val), flush=True)
h = [v for (k, L), v in vals.items() if k == 'hex']; s = [v for (k, L), v in vals.items() if k == 'sq']
ok = max(h) - min(h) < 5e-3 and max(s) - min(s) < 5e-3 and 2 < max(h) <= 4.0362 and 2 < max(s) <= 4.0362
print(('LATTICE LIMIT DONE: hexagonal 4 pi Z = %.4f (Z = %.4f), square %.4f (Z = %.4f);  FH target 2 broken, proved bound 4.0362 holds' % (
    h[-1], h[-1] / (4 * np.pi), s[-1], s[-1] / (4 * np.pi))) if ok else 'LATTICE LIMIT: CHECK FAILED')
