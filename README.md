# Planar-Director-Compatibility

Code for the paper

> **Y. Cohen, "Partner director fields: counting planar textures with prescribed splay and bend"** (2026).

A planar director field n = (cos θ, sin θ) has a splay s and a bend b. Not every pair (s, b) comes from a director, and sometimes two different directors give the same pair. The paper uses the complex curvature w = s + i b = 2∂_z n to answer three questions:

- when a director exists;
- when it is unique;
- when it has a *partner*, i.e. a second director with the same splay and bend.

The paper also discusses the elastic energy of partners.

The paper comes in two versions:

- `paper/partner_directors.tex` — the 5-page letter;
- `paper/partner_directors_appendix.tex` — the same paper with a **4-page main text and Appendices A–H** (10 more pages) that give the derivations, the worked examples, the proofs of the classification, the independence of the two real equations, the toy model and the principal symbol, and the full energetics.

This repository contains:

- the Python code that draws the data figures (Figs. 1, 3, 4, 6, and the appendix Figs. 7 and 8);
- three verification scripts:
  - `verify_paper.py` checks **every equation, example and number** of the letter numerically (261 tests);
  - `verify_appendix.py` checks **every equation of Appendices A–H** (178 tests; the toy model of Appendix G is checked exactly, with rational polynomials);
  - `verify_mathematica.py` checks that the Python code agrees with the Mathematica code (50 comparisons);
- the Mathematica code used for the symbolic work (four `.wl` scripts in the repository root) and for the energy examples (two notebooks in `mathematica/`).

## Layout

```
planar-director-compatibility/
├── README.md                     this file
├── requirements.txt              Python packages (numpy, scipy, matplotlib)
├── paper/
│   ├── partner_directors.tex     the letter (compile with pdflatex, twice)
│   ├── partner_directors.pdf
│   ├── partner_directors_appendix.tex   main text (4 pages) + Appendices A-H
│   └── partner_directors_appendix.pdf
├── figures/                      output of python/make_figures.py (PDF for the paper, PNG previews)
├── python/
│   ├── core.py                   Wirtinger derivatives, partner construction (Eq. 10),
│   │                             recovery of n from w (Eqs. 4-6), A(w) and B(w) (Eqs. 7-9)
│   ├── examples.py               closed forms of every example in the paper (Table I, Eqs. 15-18, ...)
│   ├── energy.py                 elastic energy, complex stress, the energetic examples (Fig. 6)
│   ├── streamlines.py            evenly spaced integral curves of a director field
│   ├── make_figures.py           draws Figs. 1, 3, 4, 6
│   ├── make_figures_appendix.py  draws the appendix Figs. 7 (quadratic generator) and 8 (1D family)
│   ├── verify_paper.py           checks the letter, equation by equation
│   ├── verify_appendix.py        checks Appendices A-H, equation by equation
│   └── verify_mathematica.py     checks the Python code against the Mathematica code
├── mathematica/                  the two energy notebooks, and README.md describing all Mathematica files
├── results/                      saved output of the three verification scripts
├── Automatic_Branch_Recovery.wl  the four Mathematica scripts stay in the repository root,
├── AnalyzeTwinDirectors.wl       where the links in the compatibility notes point
├── Spurious_Branch_Test.wl
└── Expand_Eq22_Compatibility.wl
```

Figures 2 and 5 are diagrams drawn with TikZ inside the `.tex` file.

## Running the code

```bash
pip install -r requirements.txt
cd python
python make_figures.py          # writes ../figures/fig_*.pdf and fig_*.png   (~5 s)
python make_figures_appendix.py # writes ../figures/fig_app_*.pdf and .png     (~5 s)
python verify_paper.py          # 261 checks of the letter                     (~10 s)
python verify_appendix.py       # 178 checks of Appendices A-H                 (~6 s)
python verify_mathematica.py    # 50 comparisons with the Mathematica code     (~5 s)
cd ../paper && pdflatex partner_directors.tex && pdflatex partner_directors.tex
pdflatex partner_directors_appendix.tex && pdflatex partner_directors_appendix.tex
```

Tested with Python 3.13, numpy 2.5, scipy 1.18 and matplotlib 3.11. The figures are deterministic: running `make_figures.py` reproduces the figures of the paper pixel for pixel.

## Where each part of the paper is in the code

| Paper | Python | Mathematica |
|---|---|---|
| Eqs. (1)–(3): complex curvature and compatibility | `core.py` (`D2z`, `D2zb`); checks in `verify_paper.py` §1 | `Automatic_Branch_Recovery.wl` |
| Eqs. (4)–(6), Table I, Fig. 1: two recovery branches | `core.recovery`, `examples.TABLE_I`, `make_figures.py` (Fig. 1) | `Automatic_Branch_Recovery.wl` |
| Eqs. (7)–(9): A(w), B(w), closed equation A² = B² | `core.A_B_explicit` | `Expand_Eq22_Compatibility.wl` |
| Eqs. (10)–(14), Fig. 2: partner directors | `core.partner_pair`, `core.partner_field` | `AnalyzeTwinDirectors.wl` |
| Eqs. (15)–(17), Fig. 3: three partner pairs | `examples.py`, `make_figures.py`, `streamlines.py` | `AnalyzeTwinDirectors.wl` |
| Eq. (18), Fig. 4: a director without a partner | `examples.no_partner` | `Spurious_Branch_Test.wl` |
| Fig. 5: classification | (diagram) — the tests (i)–(iv) are checked in `verify_paper.py` §3, §6 | |
| Eqs. (19)–(26): structure of the equations, toy model, principal symbol, constraint propagation | `verify_paper.py` §7–§10 | |
| Eqs. (27)–(30), Fig. 6: energetics of partners | `energy.py`, `make_figures.py` (Fig. 6) | `Energy_Examples_Sec11_3_3.nb`, `Energy_Examples_Sec11_4.nb` |

### The appendix version

Equation numbers below refer to `partner_directors_appendix.tex` (main text (1)–(21), appendices (A1)–(H28)).

| Appendix | Content | Checked in `verify_appendix.py` |
|---|---|---|
| A | Wirtinger calculus; three derivations of the compatibility condition (3), valid for any constant \|n\| | (A1)–(A8) |
| B | the two roots, branch switching (θ = x³ + 2x), Table I, the spurious root of e^{iz z̄}, explicit A(w), B(w), the closed equation (B13), the single-branch equation (B14), phase rotations | (B1)–(B17), Table I |
| C | partner construction, common curvature, the partner test, direct verification, opposite branches | (C1)–(C10), for four generators |
| D | worked examples: z̄/2, e^{z̄}, ½cos z̄ (s and b, the band \|f\| < 2), (5 + z̄)²/100 (Fig. 7), the director without a partner | (D1)–(D7), (14)–(16) |
| E | proof of the count 0 / 1 / 2 / ∞ (Fig. 5) | (E1) and the four cases |
| F | independence of the two real equations: the 1D families (Table II, Fig. 8) | (F1)–(F11) |
| G | toy model (string on graded springs), principal symbol, linearization, covariant derivatives, the identity (17), propagation along characteristics | (G2)–(G19), exact for the toy model |
| H | Frank energy, positivity, first and second variations, Euler–Lagrange recovery, at most one stationary partner, the annulus and square examples, anti-holomorphic stress | (H1)–(H28) |

## Conventions

- `z = x + i y`. The Wirtinger derivatives are `2∂_z = ∂_x − i∂_y` and `2∂_z̄ = ∂_x + i∂_y`.
- The director is the unit complex number `n = e^{iθ}`.
- The complex curvature is `w = 2∂_z n = s + i b`, with splay `s = ∇·n` and signed bend `b = ∂_x n_y − ∂_y n_x`.
- A partner pair is generated by an anti-holomorphic f(z̄) with 0 < |f| < 2:
  `n_{1,2} = (f/|f|)(±|f|/2 + i√(1 − |f|²/4))`, so that `n_1 − n_2 = f` (Eq. 10).
- The elastic energy is `E = ∫[K_s (s − s₀)² + K_b (b − b₀)²] dA`. The anisotropy is `λ = (K_s − K_b)/(K_s + K_b)`, and the complex stress is `𝒢 = conj(w − w_ref) + λ (w − w_ref)`.

## How the paper was verified

`python/verify_paper.py` tests each claim *independently of how it was derived*:

- **Derivatives** are taken by finite differences of the director itself, never from the closed forms being tested.
- **Integrals** are computed with two different quadratures: Gauss–Legendre, and scipy's adaptive rule (the analogue of `NIntegrate`).
- **Sampling.** Each identity is evaluated at many random points, with a fixed seed so the run is repeatable.
- **Figures.**
  - Every drawn integral curve is compared with an accurate integral curve; the largest deviation is 0.035 of a line width.
  - Every plotted closed form (s, b, |f|, the residual of Eq. 18) is checked against first-principles derivatives.
  - Every plot window is checked to lie inside the domain of its partner pair.

Result: **261 of 261 tests pass** (`results/verify_paper_output.txt`), and `verify_appendix.py` gives **178 of 178** (`results/verify_appendix_output.txt`). Two notes from the runs:

- In the energy document (Sec. 11.3.3) and in the plot title of `Energy_Examples_Sec11_3_3.nb`, the energy of the square example is written as 0.825. The correct value is 0.8213. The notebook computes it correctly; only the typed label is wrong. The letter does not quote this number; the appendix version quotes the correct value, E₀ ≈ 0.821.
- The domain of the pair f = ½cos z̄ is bounded by the wavy curve cosh 2y = 32 − cos 2x, whose height |y| runs from 2.063 to 2.095. The letter's "|y| ≲ 2.08" is approximate (the appendix version states the band exactly); the window |y| ≤ 2 used in Fig. 3 lies inside the domain.

`python/verify_mathematica.py` transcribes every formula of the Mathematica files literally and compares it with the Python code: **50 of 50 agree** (`results/verify_mathematica_output.txt`). The remarks on the Mathematica files (a label exchange and a sign choice in two templates) are listed in `mathematica/README.md`.

## Citation

If you use this code, please cite the paper above.
