# The resolution gap of the arrow of time at the quantum limit: a logarithmic lower bound for every density operator

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25156586.svg)](https://doi.org/10.5281/zenodo.25156586)
[![verify](https://github.com/neginyan/resolution-gap-quantum-limit/actions/workflows/verify.yml/badge.svg)](https://github.com/neginyan/resolution-gap-quantum-limit/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Interval-arithmetic certificates and numerical checks for the paper by **Taishi Namba** (Independent Researcher, Atsugi, Kanagawa, Japan).
Paper (all versions): doi:[10.5281/zenodo.25156586](https://doi.org/10.5281/zenodo.25156586). Code (all versions): doi:[10.5281/zenodo.25156501](https://doi.org/10.5281/zenodo.25156501).

## The result in brief

The pendulum near its upper equilibrium is coarse-grained by an isotropic Gaussian of width σ, and the resolution gap g measures how far the critical coarse-graining rate (the rate at which the width must grow for the coarse-grained entropy not to decrease) falls short of the maximal strain rate of the flow. For classical states the law g ≥ c/√(ln(1/σ) + C) is known, with the optimal power. For a quantum state the Wigner function is coarse-grained; the result is a probability density for every state exactly when σ² ≥ ħ/2, and at σ² = ħ/2 (the Husimi scale) it is the Husimi function. Write η = ħ/(2σ²) ∈ (0, 1].

- **Theorem 5 (η < 1).** Every density operator with Var(ẑ) ≤ π² satisfies |σJg_Q − Γ| ≤ Γ/4 and g_Q ≥ c′_η/√(ln(1/σ) + C′_η), c′_η = 0.06857√(1−η), C′_η = 2.643 + ½ ln(1/(1−η)), for σ ≤ σ₀(η) (σ₀(½) = 6.6×10⁻⁶); the relative remainder tends to zero with σ (≤ 0.0177 for η ≤ ½, σ ≤ 2.3×10⁻⁸). The proof splits the states by their Fisher information. At η = 0 it contains the classical bound g ≥ 0.0685/√(ln(1/σ) + 2.643) for σ ≤ 4.1×10⁻⁵ of the companion paper, with no moment condition besides the variance of the position (Corollary 6). No condition on the momentum is assumed anywhere: the finite first moment of the classical proofs is not needed (Lemma C3).
- **Theorem 7 (the Husimi scale).** Every density operator with Var(ẑ) ≤ π² satisfies g_Q ≥ 0.0172/√(ln(1/σ) + 3.45) for σ ≤ 2.3×10⁻⁸ (0.0176 for σ ≤ 10⁻⁸).
- **Theorem 8 (pure states at the Husimi scale).** No logarithm: g_Q ≥ 0.3530 for σ ≤ 10⁻⁶, tending to 1/(2√2); no variance condition.
- **Theorem 9 (mixed states attain the logarithm).** Mixtures of coherent states whose Glauber–Sudarshan P function is the localized-ripple state of the companion paper have g_Q ≤ 1.1235/√(ln(1/σ) − 6.057) ≤ 1.388/√(ln(1/σ)) for σ ≤ 2.3×10⁻⁸, g_Q < 0.3530 (below the bound for every pure state) for every σ ≤ 7.4×10⁻⁸, and limsup g_Q√(ln(1/σ)) ≤ √(1+λ) for every λ > 0.
- **Theorems 11 and 12 (one law for all widths).** The strain-deficit form, the leading term of the gap, satisfies Γ/(σJ) ≥ 0.0179/√(ln(1/σ) + 3.60) uniformly in η ∈ [0, 1], and every density operator with Var(ẑ) ≤ π² satisfies g_Q ≥ 0.0156/√(ln(1/σ) + 3.60) for every η ∈ [0, 1] and σ ≤ 2.3×10⁻⁸.

Numerically (not proved), mixtures of coherent states squeezed along the unstable direction lower the strain-deficit ratio of the states of Theorem 9 by the factor 0.70, towards the classical constant 1/√2 (Section X.C).

## Verify

```bash
pip install -r requirements.txt
python3 verify_all.py                      # quick: every interval-arithmetic certificate + shortened numerical checks (a few minutes)
python3 verify_all.py --full               # full: the numerical checks at the sizes reported in the paper (several hours)
python3 verify_all.py --only husimi_scale  # only one directory (blurred, husimi_scale or zeros)
```

Each job writes its log to `results/quick/` or `results/full/` and passes when its success line appears and no failure marker does. The interval arithmetic is the 60-digit outward-rounded decimal class `iv.py` of the repository of the classical paper (unchanged copy, identical in the three folders). The certificates use only the Python standard library; the numerical checks use NumPy, SciPy and mpmath. The repository contains the logs of the quick run and, for the check of states without a finite first moment (`blurred/fv_noq1_check.py`), also the log of the full run reported in the paper.

## What is where

Theorem, lemma, table and section numbers are those of the paper (REVTeX version, one running number for the results of the main text).

| paper | what is checked | script (folder `src/…`) |
|---|---|---|
| Proposition 20, Section V | c_X and the constants of Section V used by the certificates below (the module also checks a threshold argument that the paper does not use) | `blurred/run_all.py --sections constants` (`constants.py`) |
| Section V (Lemmas 22–24, Propositions 25, 27) | identities and bounds on families of states for η < 1; wrong versions as power checks; attacks (full) | `blurred/run_all.py --sections verify,classical` / `attack` |
| Section V (split by the information), Section XI | the three bounds used outside the threshold, on families and by direct search; wrong versions | `blurred/ft1_jsplit_check.py` |
| Lemmas C2 and C3, Section XI | states without a finite first moment (mixtures of coherent states with a heavy-tailed momentum, pure states with a jump or a singularity, number states with weights ∝ 1/(n ln² n)): the gap formula is finite and converges along approximating sequences, the limit does not depend on the sequence, the bounds of Section V hold; wrong versions (the first moment, the absolute flux integral) are flagged as divergent | `blurred/fv_noq1_check.py` |
| Theorem 35, Theorem 41, Theorem 8 (Table IV), Corollary 58 | Z₁ ≤ 4.0362, C_D, the pure-state table, nearly pure states | `husimi_scale/fi_constants.py` |
| Theorem 36, Theorem 44, Theorem 45 | ψ(J), R₄, the small-information bracket b | `husimi_scale/fm_constants.py` |
| (independent recomputation) | Z₁, ψ, u_jl and their tail, k̄_jl, R₄, the brackets of Theorem 45 and the constants of Theorem B1, from the formulas without importing the other scripts; every upper bound rounded up | `husimi_scale/fn_constants.py` |
| Lemma 48, Theorem 52, Corollary 53, Theorem 55, Theorem B1 | B̂ ≥ 7B/8, the strain-deficit form at the Husimi scale (0.01958, 3.4474, 𝒫), ε₀, c_O, f_O | `husimi_scale/fk_constants.py` |
| Theorem 7, Table III | the split by the information at the Husimi scale: 0.0172, 0.0176, the shrinking bracket | `husimi_scale/fo_constants.py` |
| Theorem 47 | the relative remainder for ħ/2 ≤ σ² ≤ ħ (constants at θ = 2) | `husimi_scale/fr_constants_A.py` |
| Theorem 5 (a), (b), Table II, Corollary 6, Theorem 11, Theorem 12, Table V | the split by the information for η < 1 (inside and outside bounds, σ₀(η)); the junction at η = 17/20 with Theorem 47 at θ = 20/17; the pairs (0.0179, 3.60) and (0.0156, 3.60) | `husimi_scale/ft_constants_A.py` (re-runs `fr_constants_A.py`) |
| Theorem 9, Table I, Corollary 10 | the localized-ripple mixtures: 1.1235/√(ℓ − 6.057) and 1.388/√ℓ for σ ≤ 2.3×10⁻⁸, 0.35286 for σ ≤ 7.4×10⁻⁸, the single widths of Table I, the asymptotic constant | `husimi_scale/ft_constants_B.py` (uses `u9_bound.py`, `u9_params.py`) |
| Theorem 41, Lemmas 39, 40, 42, 43, Theorem 44 | the Landau-level expansion and the relative remainder on states with positive Husimi function | `husimi_scale/fn_verify.py` |
| Lemma 46, Theorem 47 | the expansion with two shifts against the Wigner function on 11 families and random mixtures, η = 0.5 … 1; five wrong versions | `husimi_scale/fr_expansion_check.py` |
| Theorem 9, Section XI | the gap of the localized-ripple mixtures for every η ∈ [0, 1] (`ft_state.py`) against a direct computation from the definition; wrong versions | `husimi_scale/ft_bruteforce.py` |
| Table I, Section XI | g_Q for σ = 10⁻⁴ … 10⁻¹⁰⁰, comparison with √2 times the classical gap at the width √2σ, the Moyal correction, wrong transplants | `husimi_scale/ft2_table.py` |
| Section XI | relative remainder of the localized-ripple mixtures at small widths, η = 0 … ½, against the certified bounds of Table II | `husimi_scale/ft1_small_sigma.py` |
| Section X.C (numerical only) | mixtures of squeezed coherent states: the strain-deficit ratio against the squeeze factor | `husimi_scale/ft2_squeezed.py` |
| Appendix C | the six quantities converge along the positive approximants | `husimi_scale/fn_limits.py` |
| Theorem 36, Section X.C | attack on the stability bound; ζ against J(1 + ln 1/J) | `husimi_scale/fn_attack.py`, `husimi_scale/fm_attack_Z.py` (full) |
| Sections X.A, XI | states with negative Wigner function and small strain-deficit form, σ down to 10⁻⁴: the deviation \|σJg_Q/Γ − 1\|/σ | `husimi_scale/fn_corner.py` |
| Section IX.A | S_p ≤ (5/2)Γ, Theorem 44 with S_p → (5/2)Γ, monotonicity of β_out | `husimi_scale/fo_split.py` |
| Section X.B | the first-order condition fails on ripples; Corollary 53 not broken | `husimi_scale/fk_attack_w3.py` (full) |
| Theorem 35 | vortex lattices: hexagonal 3.7704 | `zeros/lattice_limit.py` |
| Section IX.B | smallest gap of pure states found at σ = 0.1 and 0.05 | `zeros/pure_min.py` (full) |

The scripts in `src/` are unchanged copies of the scripts that produced the numbers of the paper (their file names and comments carry the labels of the working stages); only `verify_all.py` was written for this repository. Some scripts import others from the same folder (`iv.py`, `fnlib.py`, `flgrid.py`, `flrad.py`, `fmlib.py`, `fjlib.py`, `frlib.py`, `qgap.py`, `ffcore.py`, `families.py`, `attack.py`, `cutcore.py`, `filib.py`, `fhlib.py`, `families_fh.py`, `zstrength.py`, `ft_state.py`, `u9_state.py`); `fr_constants_A.py` also loads `src/blurred/constants.py`.

**Code from the companion paper.** `src/husimi_scale/u9_bound.py`, `u9_params.py` and `u9_state.py` are unchanged copies from the repository of the companion paper *The order of the strain maximum decides how closely Gaussian coarse-graining can approach the maximal strain rate* (T. Namba, 2026; [doi:10.5281/zenodo.25153690](https://doi.org/10.5281/zenodo.25153690); code: [neginyan/strain-maximum-order](https://github.com/neginyan/strain-maximum-order), [doi:10.5281/zenodo.25153545](https://doi.org/10.5281/zenodo.25153545)). `u9_bound.py` evaluates the explicit numbers of its Appendix D in interval arithmetic; here it is run with the interval class `iv.py` of this repository.

| folder | content |
|---|---|
| `src/blurred/` | widths σ² > ħ/2 (Theorem 5): families of states and numerical checks |
| `src/husimi_scale/` | the Husimi scale σ² = ħ/2, the widths ħ/2 ≤ σ² ≤ ħ, and the certificates of Theorems 5 and 7–12 |
| `src/zeros/` | zeros of the Husimi function: vortex lattices, pure states |
| `results/` | logs written by `verify_all.py` |

## Related work by the author

- T. Namba, *The order of the strain maximum decides how closely Gaussian coarse-graining can approach the maximal strain rate*, Zenodo (2026), [doi:10.5281/zenodo.25153690](https://doi.org/10.5281/zenodo.25153690) (companion paper; code: [doi:10.5281/zenodo.25153545](https://doi.org/10.5281/zenodo.25153545)).
- T. Namba, *The sharp logarithmic lower bound on the resolution gap of the arrow of time for every state*, Zenodo (2026), [doi:10.5281/zenodo.24585504](https://doi.org/10.5281/zenodo.24585504) (code: [doi:10.5281/zenodo.24585315](https://doi.org/10.5281/zenodo.24585315)).
- T. Namba, *Where the resolution gap comes from: a round eye, a stretching flow, and the price of curvature*, Zenodo (2026), [doi:10.5281/zenodo.24859834](https://doi.org/10.5281/zenodo.24859834).
- T. Namba, *How fine can a hidden ripple be? A two-sided logarithmic law for the resolution gap of the arrow of time*, Zenodo (2026), [doi:10.5281/zenodo.23746971](https://doi.org/10.5281/zenodo.23746971).

These papers and their repositories are not changed by this work.

## Use of AI assistants

The study was carried out with AI assistants (Anthropic Claude, Google Gemini and OpenAI ChatGPT). Their roles are described in the acknowledgments of the paper. The author directed the research and takes full responsibility for it.

## Citation

Please cite the paper ([doi:10.5281/zenodo.25156586](https://doi.org/10.5281/zenodo.25156586)) and this repository ([doi:10.5281/zenodo.25156501](https://doi.org/10.5281/zenodo.25156501)); see `CITATION.cff`.

## License

MIT © 2026 Taishi Namba
