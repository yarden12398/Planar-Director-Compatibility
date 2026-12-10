"""
verify_mathematica.py -- compares the Python code with the Mathematica code (the four .wl scripts in the
repository root and the two energy notebooks in ../mathematica).

Every Mathematica definition is transcribed LITERALLY into Python (the Mathematica line is quoted
in the comment above it), evaluated at random points, and compared with the corresponding
function used for the paper (examples.py, energy.py, core.py).  Derivatives that Mathematica
takes symbolically (D[...], dz[...]) are taken here by finite differences of the transcribed
expression, so nothing is shared with the Python closed forms.  Integrals that Mathematica does
with NIntegrate are done with scipy (adaptive Gauss-Kronrod) and with Gauss-Legendre.

Files checked:
  Energy_Examples_Sec11_3_3.nb   (Ex_1_2.nb)   -- Examples 1-2 of Sec. 11.3.3 of the energy document
  Energy_Examples_Sec11_4.nb     (EX3_4.nb)    -- Examples 1-2 of Sec. 11.4
  AnalyzeTwinDirectors.wl, Automatic_Branch_Recovery.wl, Spurious_Branch_Test.wl,
  Expand_Eq22_Compatibility.wl                 -- the scripts already on GitHub

Usage:   python verify_mathematica.py      (about 20 s)
"""
import math
import sys

import numpy as np
from scipy import integrate

import examples as ex
import energy as en
from core import Dx, Dy, D2z, D2zb, laplacian, partner_pair, recovery, A_B_explicit

rng = np.random.default_rng(7)
conj = np.conj
RESULTS, NOTES = [], []
Sqrt, Exp, Cos, Sin, ArcCos, Pi, I = np.sqrt, np.exp, np.cos, np.sin, np.arccos, np.pi, 1j


def check(label, err, tol):
    e = float(np.max(np.abs(err))); ok = e <= tol
    RESULTS.append((ok, label, e))
    print('  [%s] %-92s max diff %.1e  (tol %.0e)' % ('PASS' if ok else 'FAIL', label, e, tol))


def check_true(label, cond, info=''):
    ok = bool(np.all(cond)); RESULTS.append((ok, label, 0.0))
    print('  [%s] %-92s %s' % ('PASS' if ok else 'FAIL', label, info))


def note(text):
    NOTES.append(text); print('  [NOTE] ' + text)


def section(title):
    print('\n' + '=' * 116 + '\n' + title + '\n' + '=' * 116)


def dz(F):                     # Mathematica:  dz[f_] := (D[f,x] - I*D[f,y])/2
    return lambda x, y: 0.5*D2z(F)(x, y)


def annulus_points(k):
    r = rng.uniform(1.45, 2.2, k); p = rng.uniform(0, 2*np.pi, k); return r*np.cos(p), r*np.sin(p)


def square_points(k):
    return rng.uniform(-0.5, 0.5, k), rng.uniform(0, 1, k)


def subdivide(a, b, n):        # Mathematica:  Subdivide[a, b, n]  ->  n + 1 equally spaced points
    return np.linspace(a, b, n + 1)


ANN = en.AnnulusExample(400)
SQ = en.SquareExample(100)

# =========================================================================================
section('A. Energy_Examples_Sec11_3_3.nb (Ex_1_2.nb), Example 1: annulus, f = 2/zbar, lambda = 0')
# =========================================================================================
rExpr = lambda x, y: Sqrt(x**2 + y**2)                                      # rExpr=Sqrt[x^2+y^2]
# n1Ex1=((x+I*y)/rExpr)*(1/rExpr+I*Sqrt[rExpr^2-1]/rExpr);  n2Ex1 with -1/rExpr
n1Ex1 = lambda x, y: ((x + I*y)/rExpr(x, y))*(1/rExpr(x, y) + I*Sqrt(rExpr(x, y)**2 - 1)/rExpr(x, y))
n2Ex1 = lambda x, y: ((x + I*y)/rExpr(x, y))*(-1/rExpr(x, y) + I*Sqrt(rExpr(x, y)**2 - 1)/rExpr(x, y))
x, y = annulus_points(40)
check('n1Ex1, n2Ex1 = the pair of Eq. (10) with f = 2/zbar (Python: core.partner_pair)',
      np.abs(n1Ex1(x, y) - partner_pair(ex.f_annulus(x, y))[0]) + np.abs(n2Ex1(x, y) - partner_pair(ex.f_annulus(x, y))[1]), 1e-14)
n1x1 = lambda x, y: n1Ex1(x, y).real; n1y1 = lambda x, y: n1Ex1(x, y).imag
s1Ex1 = Dx(n1x1)(x, y) + Dy(n1y1)(x, y)                                     # D[n1x1,x]+D[n1y1,y]
b1Ex1 = Dx(n1y1)(x, y) - Dy(n1x1)(x, y)                                     # D[n1y1,x]-D[n1x1,y]
check('printed check "s = 0, b = 1/Sqrt[r^2-1]"', np.abs(s1Ex1) + np.abs(b1Ex1 - 1/Sqrt(x**2 + y**2 - 1)), 1e-9)
# GEx1=(Sqrt[rExpr^2-1]-3/2)-I*(rExpr^2-3)/2
GEx1 = lambda x, y: (Sqrt(rExpr(x, y)**2 - 1) - 3/2) - I*(rExpr(x, y)**2 - 3)/2
r = rExpr(x, y)
s0Ex1 = lambda r: 3/2 - Sqrt(r**2 - 1)                                       # s0Ex1[r_]:=3/2-Sqrt[r^2-1]
b0Ex1 = lambda r: 1/Sqrt(r**2 - 1) - (r**2 - 3)/2                            # b0Ex1[r_]:=1/Sqrt[r^2-1]-(r^2-3)/2
check('GEx1 = conj(w - w_ref) with w_ref = s0Ex1 + i b0Ex1  (Python: energy.stress, lambda = 0)',
      GEx1(x, y) - en.stress(1j/Sqrt(r**2 - 1), s0Ex1(r) + 1j*b0Ex1(r), 0.0), 1e-14)
check('s0Ex1, b0Ex1 = AnnulusExample.s0, .b0', np.abs(s0Ex1(ANN.R) - ANN.s0) + np.abs(b0Ex1(ANN.R) - ANN.b0), 1e-14)
dzG = dz(GEx1)(x, y)
check('printed check Im(n1*dzG) = 0', np.imag(n1Ex1(x, y)*dzG), 1e-9)
check_true('printed check Re(n1*dzG) > 0', np.real(n1Ex1(x, y)*dzG) > 0, '(min = %.3f)' % np.real(n1Ex1(x, y)*dzG).min())
check('printed check Im(n2*dzG) = 1', np.imag(n2Ex1(x, y)*dzG) - 1, 1e-9)
etaEx1 = lambda r: (r**2 - 2)*(5 - r**2)                                     # etaEx1[r_]:=(r^2-2)*(5-r^2)
betaEx1 = lambda r: ArcCos(1/r)                                              # betaEx1[r_]:=ArcCos[1/r]
betaPEx1 = lambda r: 1/(r*Sqrt(r**2 - 1))                                    # betaPEx1[r_]:=1/(r*Sqrt[r^2-1])
rr = ANN.R; h = 1e-6
etaPEx1 = (etaEx1(rr + h) - etaEx1(rr - h))/(2*h)                             # etaPEx1 = D[etaEx1[rr],rr]
check('etaEx1, D[etaEx1] = AnnulusExample.eta, .etap', np.abs(etaEx1(rr) - ANN.eta) + np.abs(etaPEx1 - ANN.etap), 1e-8)
check('betaEx1, betaPEx1 = AnnulusExample.beta, .betap; betaPEx1 = d(betaEx1)/dr',
      np.abs(betaEx1(rr) - ANN.beta) + np.abs(betaPEx1(rr) - ANN.betap) + np.abs((betaEx1(rr + h) - betaEx1(rr - h))/(2*h) - betaPEx1(rr)), 1e-8)

def E_Ex1(eps, k):
    """E1Ex1 / E2Ex1, transcribed literally and integrated with scipy.quad (like NIntegrate)."""
    def f(r):
        psi = (betaEx1(r) if k == 1 else Pi - betaEx1(r)) + eps*etaEx1(r)
        psiP = (betaPEx1(r) if k == 1 else -betaPEx1(r)) + eps*2*r*(7 - 2*r**2)
        sVal = -Sin(psi)*psiP + Cos(psi)/r; bVal = Cos(psi)*psiP + Sin(psi)/r
        return ((sVal - s0Ex1(r))**2 + (bVal - b0Ex1(r))**2)*r
    return 2*Pi*integrate.quad(f, Sqrt(2), Sqrt(5), epsabs=1e-13, epsrel=1e-13)[0]

epsList1 = subdivide(-0.14, 0.08, 36)
check('E1Ex1, E2Ex1 on epsList1 (37 points) = AnnulusExample.energy (the curves of Fig. 6(b))',
      [E_Ex1(e, k) - ANN.energy(e, k) for e in epsList1 for k in (1, 2)], 1e-11)
check('printed check "E[n1] = E[n2] = Pi"', np.array([E_Ex1(0, 1), E_Ex1(0, 2)]) - np.pi, 1e-12)

# =========================================================================================
section('B. Energy_Examples_Sec11_3_3.nb (Ex_1_2.nb), Example 2: square, f = e^zbar, lambda = 0')
# =========================================================================================
n1Ex2 = lambda x, y: Exp(-I*y)*(Exp(x)/2 + I*Sqrt(4 - Exp(2*x))/2)        # n1Ex2=Exp[-I*y]*(Exp[x]/2+I*Sqrt[4-Exp[2*x]]/2)
n2Ex2 = lambda x, y: Exp(-I*y)*(-Exp(x)/2 + I*Sqrt(4 - Exp(2*x))/2)
x, y = square_points(40)
check('n1Ex2, n2Ex2 = the pair of Eq. (10) with f = e^zbar', np.abs(n1Ex2(x, y) - partner_pair(ex.f_exp(x, y))[0])
      + np.abs(n2Ex2(x, y) - partner_pair(ex.f_exp(x, y))[1]), 1e-14)
check('n1Ex2, n2Ex2 = SquareExample.n(1), n(2) at the quadrature nodes',
      np.abs(n1Ex2(SQ.XX, SQ.YY) - SQ.n(1)) + np.abs(n2Ex2(SQ.XX, SQ.YY) - SQ.n(2)), 1e-14)
nx2 = lambda x, y: n1Ex2(x, y).real; ny2 = lambda x, y: n1Ex2(x, y).imag
s1Ex2 = lambda x, y: Dx(nx2)(x, y) + Dy(ny2)(x, y)
b1Ex2 = lambda x, y: Dx(ny2)(x, y) - Dy(nx2)(x, y)
check('s1Ex2, b1Ex2 (derivatives of n1Ex2) = Eq. (16) = SquareExample.S, .B',
      np.abs(s1Ex2(SQ.XX, SQ.YY) - SQ.S) + np.abs(b1Ex2(SQ.XX, SQ.YY) - SQ.B), 1e-9)
# GEx2=Exp[I*y]*(Exp[-x]*(3-2*Sqrt[4-Exp[2*x]])+2*I*(Exp[-x]-1))
GEx2 = lambda x, y: Exp(I*y)*(Exp(-x)*(3 - 2*Sqrt(4 - Exp(2*x))) + 2*I*(Exp(-x) - 1))
check('GEx2 = energy.G_square_lambda0 (written there as -4i e^{-x} conj(n1) + (3+2i) e^{-zbar})',
      GEx2(x, y) - en.G_square_lambda0(x, y), 1e-14)
dzG = dz(GEx2)(x, y)
check('printed checks Im(n1*dzG) = 0 and Im(n2*dzG) = e^x', np.abs(np.imag(n1Ex2(x, y)*dzG)) + np.abs(np.imag(n2Ex2(x, y)*dzG) - Exp(x)), 1e-9)
check_true('printed check Re(n1*dzG) > 0', np.real(n1Ex2(x, y)*dzG) > 0)
# s0Ex2 = s1Ex2 - Re[GEx2],  b0Ex2 = b1Ex2 + Im[GEx2]
s0Ex2 = lambda x, y: s1Ex2(x, y) - GEx2(x, y).real
b0Ex2 = lambda x, y: b1Ex2(x, y) + GEx2(x, y).imag
S0, B0 = SQ.reference_lambda0(en.G_square_lambda0(SQ.XX, SQ.YY))
check('s0Ex2, b0Ex2 = SquareExample.reference_lambda0', np.abs(s0Ex2(SQ.XX, SQ.YY) - S0) + np.abs(b0Ex2(SQ.XX, SQ.YY) - B0), 1e-9)
theta1Ex2 = lambda x, y: -y + ArcCos(Exp(x)/2)                               # theta1Ex2[x_,y_]:=-y+ArcCos[Exp[x]/2]
theta2Ex2 = lambda x, y: -y + Pi - ArcCos(Exp(x)/2)
etaEx2 = lambda x, y: Cos(Pi*x)*Sin(Pi*y)                                    # etaEx2[x_,y_]:=Cos[Pi*x]*Sin[Pi*y]
check('theta1Ex2, theta2Ex2 are the angles of n1Ex2, n2Ex2',
      np.abs(Exp(1j*theta1Ex2(x, y)) - n1Ex2(x, y)) + np.abs(Exp(1j*theta2Ex2(x, y)) - n2Ex2(x, y)), 1e-14)

def E_square_literal(eps, k, s0f, b0f, Ks=1.0, Kb=1.0, nodes=None):
    """E1Ex2 / E2Ex2 / evalEnergyEx2: the integrand transcribed literally; th_x, th_y and eta_x,
    eta_y by finite differences (Mathematica: th1x[x_,y_]=D[theta1Ex2[x,y],x], ...)."""
    th0 = theta1Ex2 if k == 1 else theta2Ex2
    def integrand(x, y):
        th = th0(x, y) + eps*etaEx2(x, y)
        tx = Dx(th0)(x, y) + eps*Dx(etaEx2)(x, y); ty = Dy(th0)(x, y) + eps*Dy(etaEx2)(x, y)
        return Ks*(-Sin(th)*tx + Cos(th)*ty - s0f(x, y))**2 + Kb*(Cos(th)*tx + Sin(th)*ty - b0f(x, y))**2
    if nodes == 'scipy':
        return integrate.dblquad(lambda y, x: integrand(x, y), -0.5, 0.5, 0, 1, epsabs=1e-11, epsrel=1e-11)[0]
    return np.sum(SQ.WW*integrand(SQ.XX, SQ.YY))

epsList2 = subdivide(-0.32, 0.16, 28)
check('E1Ex2, E2Ex2 on epsList2 (29 points) = SquareExample.energy',
      [E_square_literal(e, k, s0Ex2, b0Ex2) - SQ.energy(e, k, S0, B0) for e in epsList2 for k in (1, 2)], 1e-8)
E0Ex2 = E_square_literal(0, 1, s0Ex2, b0Ex2, nodes='scipy')
check('E0Ex2 = E1Ex2[0] = E2Ex2[0] (scipy adaptive integration, like NIntegrate)',
      np.array([E0Ex2, E_square_literal(0, 2, s0Ex2, b0Ex2, nodes='scipy')]) - SQ.energy(0, 1, S0, B0), 1e-8)
note('Ex_1_2.nb computes E0Ex2 correctly (%.6f), but the plot title is the hard-coded string '
     '"Energy Profile (E0 ~ 0.825)" -- the same slip as in the energy document.  Fix: write 0.821, or '
     'use PlotLabel -> Row[{"Energy Profile (E0 = ", NumberForm[E0Ex2, 4], ")"}].' % E0Ex2)

# =========================================================================================
section('C. Energy_Examples_Sec11_4.nb (EX3_4.nb), Example 1: annulus, lambda = +1 (Ks = 1, Kb = 0, s0 = 0)')
# =========================================================================================
rSq = lambda x, y: x**2 + y**2                                               # rSq=x^2+y^2
n1x1 = lambda x, y: (x - y*Sqrt(rSq(x, y) - 1))/rSq(x, y)                    # n1x1=(x-y*Sqrt[rSq-1])/rSq
n1y1 = lambda x, y: (y + x*Sqrt(rSq(x, y) - 1))/rSq(x, y)                    # n1y1=(y+x*Sqrt[rSq-1])/rSq
n2x1 = lambda x, y: (-x - y*Sqrt(rSq(x, y) - 1))/rSq(x, y)                   # n2x1=(-x-y*Sqrt[rSq-1])/rSq
n2y1 = lambda x, y: (-y + x*Sqrt(rSq(x, y) - 1))/rSq(x, y)                   # n2y1=(-y+x*Sqrt[rSq-1])/rSq
x, y = annulus_points(40)
n1p, n2p, wp = ex.annulus_pair(x, y)
check('n1x1 + i n1y1, n2x1 + i n2y1 = examples.annulus_pair (same pair as in Ex_1_2.nb)',
      np.abs(n1x1(x, y) + 1j*n1y1(x, y) - n1p) + np.abs(n2x1(x, y) + 1j*n2y1(x, y) - n2p), 1e-14)
s1 = Dx(n1x1)(x, y) + Dy(n1y1)(x, y); s2 = Dx(n2x1)(x, y) + Dy(n2y1)(x, y)
b1 = Dx(n1y1)(x, y) - Dy(n1x1)(x, y); b2 = Dx(n2y1)(x, y) - Dy(n2x1)(x, y)
check('printed checks s1 = s2 = 0, b1 = b2 = 1/Sqrt[r^2-1]; so G = 2 s = 0',
      np.abs(s1) + np.abs(s2) + np.abs(b1 - b2) + np.abs(b1 - 1/Sqrt(rSq(x, y) - 1)), 1e-9)

def E_deg(eps, k):
    """E1Deg / E2Deg: 2 Pi NIntegrate[sDeg[r,eps]^2 r, {r, Sqrt[2], Sqrt[5]}]."""
    def f(r):
        psi = (betaEx1(r) if k == 1 else Pi - betaEx1(r)) + eps*etaEx1(r)
        psiP = (betaPEx1(r) if k == 1 else -betaPEx1(r)) + eps*2*r*(7 - 2*r**2)      # etaPEx1[r_]:=2*r*(7-2*r^2)
        return (-Sin(psi)*psiP + Cos(psi)/r)**2*r
    return 2*Pi*integrate.quad(f, Sqrt(2), Sqrt(5), epsabs=1e-14, epsrel=1e-13)[0]

epsList1 = subdivide(-0.10, 0.10, 36)
check('E1Deg, E2Deg on epsList1 (37 points) = AnnulusExample.energy(eps, k, Ks=1, Kb=0, s0=0)',
      [E_deg(e, k) - ANN.energy(e, k, Ks=1.0, Kb=0.0, s0=0.0) for e in epsList1 for k in (1, 2)], 1e-11)
check('printed check "E[n1] = E[n2] = 0"', np.array([E_deg(0, 1), E_deg(0, 2)]), 1e-13)

# =========================================================================================
section('D. Energy_Examples_Sec11_4.nb (EX3_4.nb), Example 2: square, lambda = 1/2 (Ks = 3, Kb = 1), G = h(zbar)')
# =========================================================================================
n1x2 = lambda x, y: (Exp(x)*Cos(y) + Sqrt(4 - Exp(2*x))*Sin(y))/2           # n1x2=(Exp[x]*Cos[y]+Sqrt[4-Exp[2*x]]*Sin[y])/2
n1y2 = lambda x, y: (-Exp(x)*Sin(y) + Sqrt(4 - Exp(2*x))*Cos(y))/2
n2x2 = lambda x, y: (-Exp(x)*Cos(y) + Sqrt(4 - Exp(2*x))*Sin(y))/2
n2y2 = lambda x, y: (Exp(x)*Sin(y) + Sqrt(4 - Exp(2*x))*Cos(y))/2
x, y = square_points(40)
check('n1x2 + i n1y2, n2x2 + i n2y2 = n1Ex2, n2Ex2 of Ex_1_2.nb (= Eq. (16))',
      np.abs(n1x2(x, y) + 1j*n1y2(x, y) - n1Ex2(x, y)) + np.abs(n2x2(x, y) + 1j*n2y2(x, y) - n2Ex2(x, y)), 1e-14)
hAnti = lambda x, y: (1/2)*Exp(x - I*y)                                      # hAnti=(1/2)*Exp[x-I*y]
check('printed check dz[hAnti] = 0', dz(hAnti)(x, y), 1e-10)
KsVal, KbVal, lam = 3.0, 1.0, 0.5
s0Zero, b0Zero = s1Ex2, b1Ex2                                                # case h = 0: w_ref = w
s0NonZero = lambda x, y: s1Ex2(x, y) - (1/3)*Exp(x)*Cos(y)                  # s0NonZero=s1Ex2-(1/3)*Exp[x]*Cos[y]
b0NonZero = lambda x, y: b1Ex2(x, y) - Exp(x)*Sin(y)                        # b0NonZero=b1Ex2-Exp[x]*Sin[y]
S0h, B0h = SQ.reference_antiholomorphic(0.5*np.exp(SQ.XX - 1j*SQ.YY), lam)
check('s0NonZero, b0NonZero = the paper\'s w_ref = w - (conj h - lam h)/(1 - lam^2)',
      np.abs(s0NonZero(SQ.XX, SQ.YY) - S0h) + np.abs(b0NonZero(SQ.XX, SQ.YY) - B0h), 1e-9)
S00, B00 = SQ.reference_antiholomorphic(0*SQ.XX, lam)
check('s0Zero, b0Zero = w_ref for h = 0', np.abs(s0Zero(SQ.XX, SQ.YY) - S00) + np.abs(b0Zero(SQ.XX, SQ.YY) - B00), 1e-9)
epsList2 = subdivide(-0.22, 0.22, 25)
check('evalEnergyEx2 on epsList2 (26 points, both h, both partners) = SquareExample.energy (Fig. 6(c))',
      [E_square_literal(e, k, s0f, b0f, KsVal, KbVal) - SQ.energy(e, k, S0_, B0_, KsVal, KbVal)
       for e in epsList2 for k in (1, 2) for s0f, b0f, S0_, B0_ in [(s0Zero, b0Zero, S00, B00), (s0NonZero, b0NonZero, S0h, B0h)]], 1e-8)
E0NonZero = E_square_literal(0, 1, s0NonZero, b0NonZero, KsVal, KbVal, nodes='scipy')
check('E0NonZero (scipy adaptive) = sinh(1)(2/3 - sin(2)/6), the "exact" value printed in the notebook',
      E0NonZero - np.sinh(1)*(2/3 - np.sin(2)/6), 1e-8)
check('E for h = 0 is 0 (scipy adaptive)', E_square_literal(0, 2, s0Zero, b0Zero, KsVal, KbVal, nodes='scipy'), 1e-12)

# =========================================================================================
section('E. AnalyzeTwinDirectors.wl (partner construction from f)')
# =========================================================================================
for fname, fgrid, (x, y) in [('zbar/2', ex.f_linear, (rng.uniform(-2.5, 2.5, 30), rng.uniform(-2.5, 2.5, 30))),
                             ('e^zbar', ex.f_exp, (rng.uniform(-4, 0.6, 30), rng.uniform(-3, 3, 30))),
                             ('cos(zbar)/2', ex.f_cos, (rng.uniform(-1.2, 1.2, 30), rng.uniform(-2, 2, 30))),
                             ('2/zbar', ex.f_annulus, annulus_points(30))]:
    F = fgrid(x, y); u, v = F.real, F.imag; rhoSq = u**2 + v**2; rho = Sqrt(rhoSq)
    # n1x=-u/2-v*Sqrt[4-rhoSq]/(2*rho);  n1y=-v/2+u*Sqrt[4-rhoSq]/(2*rho)
    # n2x=+u/2-v*Sqrt[4-rhoSq]/(2*rho);  n2y=+v/2+u*Sqrt[4-rhoSq]/(2*rho)
    mn1 = (-u/2 - v*Sqrt(4 - rhoSq)/(2*rho)) + 1j*(-v/2 + u*Sqrt(4 - rhoSq)/(2*rho))
    mn2 = (+u/2 - v*Sqrt(4 - rhoSq)/(2*rho)) + 1j*(+v/2 + u*Sqrt(4 - rhoSq)/(2*rho))
    p1, p2 = partner_pair(F)
    check('[f = %s] the pair {n1, n2} of the script equals the pair of Eq. (10)' % fname,
          np.minimum(np.abs(mn1 - p1) + np.abs(mn2 - p2), np.abs(mn1 - p2) + np.abs(mn2 - p1)), 1e-14)
    check('[f = %s] ... with the labels exchanged: script n1 = paper n2, script n2 = paper n1' % fname,
          np.abs(mn1 - p2) + np.abs(mn2 - p1), 1e-14)
note('AnalyzeTwinDirectors.wl calls "n1" the director that the paper calls n2 (in the script n2 - n1 = f, in the paper '
     'n1 - n2 = f, Eq. (10)).  The pair is the same, so nothing is wrong mathematically, but to match the paper swap the '
     'two definitions (n1x = +u/2 - ..., n1y = +v/2 + ...; n2x = -u/2 - ..., n2y = -v/2 + ...) and print n1 - n2.')

# =========================================================================================
section('F. Automatic_Branch_Recovery.wl (recovery of n from w, Eq. (6))')
# =========================================================================================
for name, (th, _) in ex.TABLE_I.items():
    if name == 'linear':
        continue                                    # R = 0: the branch sign is irrelevant there
    n0 = lambda x, y, th=th: Cos(th(x, y)) + I*Sin(th(x, y))                 # n0=Cos[theta]+I Sin[theta]
    wOriginal = D2z(n0)                                                      # wOriginal=twoDz[n0]
    x, y = rng.uniform(-1.5, 1.5, 60), rng.uniform(-1.5, 1.5, 60)
    lapTheta = laplacian(th)(x, y); keep = np.abs(lapTheta) > 1e-2; x, y, lapTheta = x[keep], y[keep], lapTheta[keep]
    wv = wOriginal(x, y); wDzbar = D2zb(wOriginal)(x, y)                     # wDzbar=twoDzbar[wOriginal]
    R2 = np.abs(wDzbar)**2 - np.abs(wv)**4                                    # R2=wDzbarAbsSq-wAbsSq^2
    branchSign = -np.sign(lapTheta)                                          # branchSign=-Sign[laplacianTheta]
    nRecovered = (-np.abs(wv)**2 + branchSign*I*Sqrt(R2))/conj(wDzbar)       # (-wAbsSq+branchSign*I*Rexpr)/wDzbarBar
    R, ne, no = recovery(wv, wDzbar)
    check('[%s] nRecovered = n0, and = core.recovery n_e + sigma n_o' % name,
          np.abs(nRecovered - n0(x, y)) + np.abs(nRecovered - (ne + branchSign*no)), 1e-6)
note('Automatic_Branch_Recovery.wl is a template: theta[x_,y_]:=() must be filled in by hand, and the line R=() '
     '("radius parameter") is unused and can be confused with R = |Lap theta|.  For the repository it is clearer to '
     'save one ready-to-run copy per Table I texture (or a list of the four thetas).')

# =========================================================================================
section('G. Spurious_Branch_Test.wl (the second pointwise root, Fig. 4 and Eq. (18))')
# =========================================================================================
def spurious(theta, x, y):
    """the script: n2Cand=(-w1AbsSq+I*Rexpr)/w1DzbarBar ; errorExpr = twoDz[n2Cand] - w1"""
    n1 = lambda x, y: Cos(theta(x, y)) + I*Sin(theta(x, y))
    w1 = D2z(n1)
    Rexpr = lambda x, y: Sqrt(np.abs(D2zb(w1)(x, y))**2 - np.abs(w1(x, y))**4)
    n2Cand = lambda x, y: (-np.abs(w1(x, y))**2 + I*Rexpr(x, y))/conj(D2zb(w1)(x, y))
    return n1(x, y), n2Cand(x, y), D2z(n2Cand)(x, y) - w1(x, y)

x, y = rng.uniform(-2, 2, 30), rng.uniform(-2, 2, 30)
N1, NALG, RES = ex.no_partner(x, y)[0], ex.no_partner(x, y)[2], ex.no_partner(x, y)[3]
n1v, n2c, err = spurious(lambda x, y: x + y**2/2, x, y)
check('[theta1 = x + y^2/2] n2Cand = n_alg of the paper (examples.no_partner)', n2c - NALG, 1e-7)
check('[theta1 = x + y^2/2] errorExpr = residual of Eq. (18)', err - RES, 1e-5)
n1v, n2c, err = spurious(lambda x, y: np.exp((x + y)/2), x, y)
check_true('[theta = e^{(x+y)/2}, second example of the document] the +iR root differs from n1 and is not a director',
           (np.abs(n2c - n1v) > 1e-3).all() and (np.abs(err) > 1e-3).all(), '(min |w2 - w1| = %.3f)' % np.abs(err).min())
n1v, n2c, err = spurious(lambda x, y: -(x + y**2/2), x, y)
check_true('[theta = -(x + y^2/2), Lap theta < 0] the script\'s "+iR" root is n1 ITSELF, so errorExpr = 0',
           np.abs(n2c - n1v).max() < 1e-6 and np.abs(err).max() < 1e-5, '(|n2Cand - n1| = %.1e)' % np.abs(n2c - n1v).max())
note('Spurious_Branch_Test.wl always takes the "+I*R" root as the candidate.  The physical root is sigma = -sgn(Lap theta), '
     'so this is right only when Lap theta1 > 0 (true for both examples in the document: Lap = 1 and Lap = e^{(x+y)/2}/2). '
     'For a texture with Lap theta1 < 0 the script would return n1 itself and report zero error.  Fix: '
     'n2Cand = (-w1AbsSq - branchSign*I*Rexpr)/w1DzbarBar with branchSign = -Sign[Laplacian of theta1].')

# =========================================================================================
section('H. Expand_Eq22_Compatibility.wl (A(w), B(w) and A^2 = B^2)')
# =========================================================================================
# Script:  q = w wbar,  p = 4 Derivative[0,1][w] Derivative[1,0][wbar]   (= |2 w_zbar|^2),
#          nEven = -q/(2 Derivative[1,0][wbar]),  nOdd = I R/(2 Derivative[1,0][wbar]),  R = Sqrt[p - q^2],
#          A = w - 2 D[nEven, z],  B = 2 D[nOdd, z]      (Derivative[1,0] = d_z, Derivative[0,1] = d_zbar)
thetaTest = lambda x, y: x**3                         # the script's comment: "Residual ... for theta(x,y) = x^3"
nTest = lambda x, y: Exp(I*thetaTest(x, y))
wTest = D2z(nTest)
x, y = rng.uniform(0.3, 1.2, 12), rng.uniform(-1, 1, 12)
dz_wbar = lambda x, y: 0.5*D2z(lambda x, y: conj(wTest(x, y)))(x, y)         # Derivative[1,0][wbar]
dzb_w = lambda x, y: 0.5*D2zb(wTest)(x, y)                                   # Derivative[0,1][w]
q = lambda x, y: wTest(x, y)*conj(wTest(x, y))
p = lambda x, y: 4*dzb_w(x, y)*dz_wbar(x, y)
Rs = lambda x, y: Sqrt((p(x, y) - q(x, y)**2).real)
nEven = lambda x, y: -q(x, y)/(2*dz_wbar(x, y))
nOdd = lambda x, y: I*Rs(x, y)/(2*dz_wbar(x, y))
A_script = wTest(x, y) - D2z(nEven)(x, y)                                     # w - 2 D[nEven, z]
B_script = D2z(nOdd)(x, y)                                                    # 2 D[nOdd, z]
wbar = lambda x, y: conj(wTest(x, y))
A_pap, B_pap = A_B_explicit(wTest(x, y), D2z(wTest)(x, y), D2zb(wTest)(x, y), D2z(wbar)(x, y), D2z(D2z(wbar))(x, y), laplacian(wTest)(x, y))
check('[theta = x^3] p = |2 w_zbar|^2 and the script\'s R = paper\'s R = |Lap theta| = 6x',
      np.abs(p(x, y) - np.abs(D2zb(wTest)(x, y))**2) + np.abs(Rs(x, y) - 6*np.abs(x)), 1e-5)
check('[theta = x^3] script A, B (from nEven, nOdd) = paper Eqs. (8)-(9)', np.abs(A_script - A_pap) + np.abs(B_script - B_pap), 1e-5)
check('[theta = x^3] residual of Eq. (22) of the document, A^2 - B^2 = 0', A_script**2 - B_script**2, 1e-4)
note('Expand_Eq22_Compatibility.wl: definitions agree with the paper.  thetaTest[x_,y_]:=() is a placeholder; the '
     'comment says the test was theta = x^3, which is reproduced here.')

# =========================================================================================
nfail = sum(not r[0] for r in RESULTS)
print('\n' + '=' * 116)
print('SUMMARY: %d comparisons, %d agree, %d disagree;  %d notes on the Mathematica code (see [NOTE] lines)'
      % (len(RESULTS), len(RESULTS) - nfail, nfail, len(NOTES)))
sys.exit(1 if nfail else 0)
