# Mathematica code: what each file does

The four scripts `Automatic_Branch_Recovery.wl`, `AnalyzeTwinDirectors.wl`, `Spurious_Branch_Test.wl` and `Expand_Eq22_Compatibility.wl` are in the **repository root** (the links in the compatibility notes point there). The two energy notebooks, `Energy_Examples_Sec11_3_3.nb` and `Energy_Examples_Sec11_4.nb`, are in this folder.

All files use the same conventions as the paper:

- `x, y` are real coordinates and `z = x + I y`.
- The director is `n = Cos[theta] + I Sin[theta]`.
- The Wirtinger derivatives are `twoDz[f] = D[f,x] - I D[f,y]` (that is, 2∂_z) and `twoDzbar[f] = D[f,x] + I D[f,y]` (that is, 2∂_z̄). The energy notebooks also use `dz[f] = (D[f,x] - I D[f,y])/2`, which is ∂_z itself.
- The complex curvature is `w = twoDz[n] = s + I b`, with splay `s = Re w` and bend `b = Im w`.
- The two partner directors are written `n1` and `n2`. In the paper `n1 - n2 = f` (Eq. 10). The older notebooks call them "twins".

Every formula in these files was transcribed into Python and compared with the code that draws the paper's figures. The script is `python/verify_mathematica.py`, and its output is `results/verify_mathematica_output.txt`. All **50 comparisons agree**. The suggested fixes below are about labels and generality; none of them changes any result in the paper.

| File | Paper | What it computes |
|---|---|---|
| `Automatic_Branch_Recovery.wl` | Eqs. (4)–(6), Table I, Fig. 1 | Recovers n from w with the branch σ = −sgn Δθ |
| `AnalyzeTwinDirectors.wl` | Eqs. (10)–(11), Fig. 3 | Builds a partner pair from an anti-holomorphic f(z̄) |
| `Spurious_Branch_Test.wl` | Eq. (18), Fig. 4 | The second pointwise root, and why it is not a director |
| `Expand_Eq22_Compatibility.wl` | Eqs. (7)–(9) | Symbolic A(w), B(w), and the closed equation A² = B² |
| `Energy_Examples_Sec11_3_3.nb` (was `Ex_1_2.nb`) | "At most one stationary partner", Fig. 6(b) | Energy examples 1–2 of Sec. 11.3.3 of the energy document |
| `Energy_Examples_Sec11_4.nb` (was `EX3_4.nb`) | "Degenerate ground states", Fig. 6(c) | Energy examples 1–2 of Sec. 11.4 |

---

## `Automatic_Branch_Recovery.wl`

1. **Operators.** Defines `twoDz`, `twoDzbar`, `conj` (complex conjugate for real x, y) and `absSq` (|·|²).
2. **Input (template).** `theta[x_,y_] := ( )` must be filled in with the texture to test, for example `Cos[x] + Sin[y]`.
3. **Fields.** `n0 = e^{iθ}` and `wOriginal = twoDz[n0]`. It plots the splay and bend as density plots and n as a vector plot.
4. **Recovery, Eqs. (4)–(6).**
   - `R2 = |2w_z̄|² − |w|⁴` and `Rexpr = Sqrt[R2]`; this is Eq. (5), and it equals |Δθ|.
   - `branchSign = −Sign[Δθ]`.
   - `nRecovered = (−|w|² + branchSign·I·R)/conj(2w_z̄)`. This is n_e + σ n_o of Eq. (6), because conj(2w_z̄) = 2w̄_z.
   - It then checks that `nRecovered − n0` simplifies to 0.
5. **Export.** Saves the three plots and a text summary into a folder named `exampleName`.

**Cross-check.** For the cubic, trigonometric and Gaussian textures of Table I, `nRecovered` equals n0 and equals the Python `core.recovery`.

**Suggestion.**
- The line `R=();` ("radius parameter") is never used, and it can be confused with R = |Δθ|. Delete it.
- To make the repository reproduce Table I directly, save one ready-to-run copy per texture, or loop over a list of the four θ's.

## `AnalyzeTwinDirectors.wl`

1. **Input.** `AnalyzeTwinDirectors[f(zbar), plotLim, name]`.
2. **(a)** Substitutes `zbar → x − I y` and checks that f is anti-holomorphic, i.e. `twoDz[f] = 0`.
3. **(b)** Computes `u = Re f`, `v = Im f` and `ρ = |f|`.
4. **(c)** Builds the two unit vectors from u, v and ρ, and checks |n|² = 1.
5. **(d)** Computes `w1 = twoDz[n1]` and `w2 = twoDz[n2]`, and checks w1 − w2 = 0.
6. **(e)–(f)** Makes vector, overlay, splay and bend plots, and exports the figures, a text summary and a copy of the notebook.

**Cross-check.** For f = z̄/2, e^{z̄}, ½cos z̄ and 2/z̄, the pair {n1, n2} built here is exactly the pair of Eq. (10).

**Labels to fix.** The labels are exchanged. The script's `n1` is the paper's n2: here n2 − n1 = f, while in the paper n1 − n2 = f. To match the paper, swap the two blocks:

```mathematica
n1x = FullSimplify[+u/2 - v*Sqrt[4-rhoSq]/(2*rho), Assumptions->domainAssumptions];
n1y = FullSimplify[+v/2 + u*Sqrt[4-rhoSq]/(2*rho), Assumptions->domainAssumptions];
n2x = FullSimplify[-u/2 - v*Sqrt[4-rhoSq]/(2*rho), Assumptions->domainAssumptions];
n2y = FullSimplify[-v/2 + u*Sqrt[4-rhoSq]/(2*rho), Assumptions->domainAssumptions];
```

Also print `n1 - n2` instead of `n2 - n1`.

## `Spurious_Branch_Test.wl`

1. **Input (template).** `theta1[x_,y_] := ( )`.
2. **Curvature.** Computes `w1 = twoDz[n1]`, `|w1|²`, `2w1_z̄` and `R`.
3. **Candidate partner.** Takes the "+I R" root: `n2Cand = (−|w1|² + I R)/conj(2 w1_z̄)`.
4. **Test.** Computes `errorExpr = twoDz[n2Cand] − w1`. If it is not 0, n1 has no partner.
5. **Plots.** Draws both directors, both splays, both bends, and |w2 − w1|, then exports them.

**Cross-check.** For θ1 = x + y²/2, `n2Cand` equals n_alg of the paper, and `errorExpr` equals the residual of Eq. (18). For θ = e^{(x+y)/2}, the second example of the document, the candidate is also not a director.

**Generality problem.**
- The physical root is σ = −sgn Δθ1, so the "+I R" root is the *other* root only when Δθ1 > 0.
- That holds for both examples in the document (Δθ = 1 and Δθ = ½e^{(x+y)/2}).
- For a texture with Δθ1 < 0, for example θ1 = −(x + y²/2), the script returns n1 itself and reports zero error. This was checked in `verify_mathematica.py`.

Fix:

```mathematica
branchSign = -Sign[D[theta1[x,y],{x,2}] + D[theta1[x,y],{y,2}]];
n2Cand = FullSimplify[(-w1AbsSq - branchSign*I*Rexpr)/w1DzbarBar];
```

## `Expand_Eq22_Compatibility.wl`

- **Part A (symbolic).** Treats w and w̄ as independent functions of (z, z̄) and defines:
  - `q = w w̄`;
  - `p = 4 ∂_z̄w ∂_z w̄` (= |2w_z̄|²);
  - `nEven = −q/(2∂_z w̄)` (= n_e);
  - `nOdd = I R/(2∂_z w̄)` (= n_o).

  It then forms `A = w − 2∂_z nEven` and `B = 2∂_z nOdd`, and substitutes R² = p − q², which removes R from A² − B². Here `Derivative[1,0]` means ∂_z and `Derivative[0,1]` means ∂_z̄. The display rules convert these into the paper's 2∂ notation.
- **Part B (test).** Substitutes a test texture `thetaTest` (a placeholder; the comment says θ = x³) and simplifies the residual of A² − B².

**Cross-check.** For θ = x³, the script's A and B equal Eqs. (8)–(9) of the paper, and A² − B² = 0.

## `Energy_Examples_Sec11_3_3.nb` (originally `Ex_1_2.nb`)

**Example 1: annulus √2 < r < √5, f = 2/z̄, λ = 0 (K_s = K_b = 1).**

- **The pair.** `n1Ex1`, `n2Ex1` are e^{iφ}(±1 + i√(r²−1))/r, which is Eq. (10) with f = 2/z̄. Their splay and bend come out as s = 0 and b = 1/√(r²−1).
- **The stress.** `GEx1 = √(r²−1) − 3/2 − (i/2)(r²−3)`. This is 𝒢 = conj(w − w_ref) for the reference fields `s0Ex1 = 3/2 − √(r²−1)` and `b0Ex1 = 1/√(r²−1) − (r²−3)/2`.
- **Stationarity checks.**
  - Im(n1 ∂_z𝒢) = 0 and Re(n1 ∂_z𝒢) > 0, so n1 is stationary and a strict local minimum.
  - Im(n2 ∂_z𝒢) = 1, so n2 is not stationary.
- **Plots.** The splay plot uses s = 0 and the bend plot uses b = 1/√(r²−1). Both are typed in by hand, but they equal the computed values.
- **Energy curves.**
  - `E1Ex1`, `E2Ex1` compute E[θ_k + εη] with θ_k = φ + β(r) or φ + π − β(r), where β = arccos(1/r), and η = (r²−2)(5−r²).
  - In radial form, s = −sin ψ ψ' + cos ψ/r and b = cos ψ ψ' + sin ψ/r, with ψ = θ − φ. The energy is E = 2π∫(…) r dr.
  - Both curves pass through E = π. The slope of the n2 curve at ε = 0 is 18π.

**Example 2: square |x| ≤ ½, 0 ≤ y ≤ 1, f = e^{z̄}, λ = 0.**

- **The stress.** `GEx2 = e^{iy}[e^{−x}(3 − 2√(4−e^{2x})) + 2i(e^{−x} − 1)]`, which is the same as −4i e^{−x} n̄1 + (3+2i) e^{−z̄}.
- **Reference fields.** s0 = s − Re 𝒢 and b0 = b + Im 𝒢.
- **Checks.** Im(n1 ∂_z𝒢) = 0 and Im(n2 ∂_z𝒢) = e^x.
- **Energy.** E1Ex2, E2Ex2 use η = cos πx sin πy.

**Cross-check.** Every formula and all 37 + 29 energy values agree with `python/energy.py`, which draws Fig. 6(b).

**Fix.** The plot title is the hard-coded text "Energy Profile (E0 ≈ 0.825)". The notebook itself computes E0Ex2 = **0.8213**, which is correct (two independent quadratures give 0.821281). Write 0.821, or let Mathematica print the value:

```mathematica
PlotLabel -> Style[Row[{"Energy Profile (E0 = ", NumberForm[E0Ex2, 4], ")"}], Bold, 12]
```

The same 0.825 appears in Sec. 11.3.3 of the energy document. The paper does not quote this number.

## `Energy_Examples_Sec11_4.nb` (originally `EX3_4.nb`)

**Example 1: λ = +1 (K_s = 1, K_b = 0, s0 = 0) on the annulus.**

- The same pair as above, written in Cartesian components.
- s1 = s2 = 0, so the energy is E = K_s∫(s − s0)² = 0 for both partners: both are global minima.
- `E1Deg`, `E2Deg` compute 2π∫ s² r dr for the perturbed directors.

**Example 2: λ = ½ (K_s = 3, K_b = 1, A_el = 2) on the square, f = e^{z̄}, with an anti-holomorphic stress 𝒢 = h(z̄).**

- **Two cases.**
  - h = 0: the reference fields are s0 = s, b0 = b.
  - h = ½e^{z̄}: s0 = s − (1/3)e^x cos y and b0 = b − e^x sin y. This is the paper's w_ref = w − (h̄ − λh)/(1 − λ²) with λ = ½.
- **Check.** `dzH = 0`.
- **Energies.** `evalEnergyEx2` gives E = 0 for h = 0, and E = sinh 1 (2/3 − sin 2/6) ≈ 0.605 for h = ½e^{z̄}. Both partners are minima.

**Cross-check.** All formulas and the 26 × 4 energy values agree with `python/energy.py`, which draws Fig. 6(c).

---

### General suggestions for these files

- The paper now says "partner". Consider renaming the "twin" labels in plot titles and file names for consistency (e.g. `AnalyzeTwinDirectors.wl` → `AnalyzePartnerDirectors.wl`). If you rename a file, update the links that point to it.
- The energy notebooks contain comments in Hebrew. For an international audience, translating them is worthwhile.
- `.nb` files are hard to read on GitHub. If you like, also save each notebook as a package (*File → Save As → Wolfram Language Package (.wl)*), as you did for the other four.
- Most scripts write their plots to a folder next to the notebook (`NotebookDirectory[]`). Do not commit those output folders. The repository's `.gitignore` already ignores `*/Section11_*_Plots/`.
