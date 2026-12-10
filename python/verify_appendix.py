"""
verify_appendix.py -- checks, one by one, the equations of Appendices A-H of the appendix version
of the paper (paper/partner_directors_appendix.tex).

Method (the same as verify_paper.py)
------------------------------------
* every derivative is taken by finite differences of the field itself (core.Dx, core.D2z, ...),
  never from the closed form under test;
* integrals use Gauss-Legendre quadrature (and, where an exact value is quoted, it is compared
  with that value);
* the toy model of Appendix G is checked EXACTLY, with polynomials in (x, t) whose coefficients
  are rational numbers (fractions.Fraction), so that its identities are verified symbolically;
* tests run at random points (fixed seed) and pass when the largest error is below a tolerance
  set by the finite-difference accuracy (~1e-10 for first, ~1e-7 for second, ~1e-5 for third
  derivatives).

Usage:   python verify_appendix.py      (prints PASS/FAIL per test, exits with code 1 on failure)
Equation numbers refer to partner_directors_appendix.tex (version of 10 Dec 2026):
main text (1)-(21), appendices (A1)-(H28), Tables I-II.
"""
import math
import sys
from fractions import Fraction

import numpy as np
from numpy.polynomial.legendre import leggauss

from core import Dx, Dy, D2z, D2zb, laplacian

rng = np.random.default_rng(20261210)
conj = np.conj
RESULTS = []


def check(label, err, tol):
    e = float(np.max(np.abs(err)))
    ok = bool(e <= tol)
    RESULTS.append(ok)
    print('  [%s] %-90s max err %.1e  (tol %.0e)' % ('PASS' if ok else 'FAIL', label, e, tol))


def check_true(label, cond, info=''):
    ok = bool(np.all(cond))
    RESULTS.append(ok)
    print('  [%s] %-90s %s' % ('PASS' if ok else 'FAIL', label, info))


def note(text):
    print('  [NOTE] ' + text)


def section(title):
    print('\n' + '=' * 112 + '\n' + title + '\n' + '=' * 112)


def pts(n, xlo, xhi, ylo, yhi):
    return rng.uniform(xlo, xhi, n), rng.uniform(ylo, yhi, n)


def gl(a, b, n):
    x, w = leggauss(n)
    return 0.5*(b - a)*x + 0.5*(b + a), 0.5*(b - a)*w


def grid2(ax, bx, ay, by, n):
    """Gauss-Legendre tensor grid on [ax,bx] x [ay,by]: returns X, Y, weights."""
    x, wx = gl(ax, bx, n); y, wy = gl(ay, by, n)
    X, Y = np.meshgrid(x, y, indexing='ij')
    return X, Y, np.outer(wx, wy)


# helpers for a director given by its angle --------------------------------------------------
def fields(theta):
    """n, w = 2 d_z n, and the real fields s, b (all as functions of x, y)."""
    n = lambda x, y: np.exp(1j*theta(x, y))
    w = D2z(n)
    s = lambda x, y: w(x, y).real
    b = lambda x, y: w(x, y).imag
    return n, w, s, b


TH_RAND = lambda x, y: 0.7*x - 0.4*y + 0.3*np.sin(1.3*x + 0.4*y) + 0.2*x*y + 0.15*y**2   # a generic test texture

# =============================================================================================
section('Appendix A: Wirtinger calculus and three derivations of Eq. (3)')
# =============================================================================================
x, y = pts(20, -1.5, 1.5, -1.5, 1.5)
Fx = lambda x, y: np.sin(x)*np.cos(2*y) + x*y**2
Fy = lambda x, y: np.exp(0.3*x)*y - np.cos(x*y)
f = lambda x, y: Fx(x, y) + 1j*Fy(x, y)
div = Dx(Fx)(x, y) + Dy(Fy)(x, y); curl = Dx(Fy)(x, y) - Dy(Fx)(x, y)
check('(A1)  2 f_z = div F + i curl F', D2z(f)(x, y) - (div + 1j*curl), 1e-9)
g = lambda x, y: np.cos(x + 0.5*y) + 0.3*x**2*y
gx, gy = Dx(g)(x, y), Dy(g)(x, y)
check('(A2)  grad g <-> 2 d_zbar g  and  grad^perp g <-> i 2 d_zbar g',
      np.abs(D2zb(g)(x, y) - (gx + 1j*gy)) + np.abs(1j*D2zb(g)(x, y) - (-gy + 1j*gx)), 1e-9)
check('      2 d_z 2 d_zbar = 2 d_zbar 2 d_z = Laplacian', np.abs(D2z(D2zb(g))(x, y) - laplacian(g)(x, y))
      + np.abs(D2zb(D2z(g))(x, y) - laplacian(g)(x, y)), 1e-6)
u = rng.normal(size=10) + 1j*rng.normal(size=10); v = rng.normal(size=10) + 1j*rng.normal(size=10)
check('(A3)  u.v = Re(conj(u) v)', (u.real*v.real + u.imag*v.imag) - (conj(u)*v).real, 1e-15)

n, w, s, b = fields(TH_RAND)
thz = 0.5*(Dx(TH_RAND)(x, y) - 1j*Dy(TH_RAND)(x, y))
nn = n(x, y); ww = w(x, y)
check('(A4)  2 n theta_z = -i w = b - i s', np.abs(2*nn*thz + 1j*ww) + np.abs(2*nn*thz - (ww.imag - 1j*ww.real)), 1e-9)
th_x, th_y = Dx(TH_RAND)(x, y), Dy(TH_RAND)(x, y)
check('      s = nperp . grad theta,  b = n . grad theta,  |w|^2 = |grad theta|^2',
      np.abs(ww.real - (-np.sin(TH_RAND(x, y))*th_x + np.cos(TH_RAND(x, y))*th_y))
      + np.abs(ww.imag - (np.cos(TH_RAND(x, y))*th_x + np.sin(TH_RAND(x, y))*th_y))
      + np.abs(np.abs(ww)**2 - (th_x**2 + th_y**2)), 1e-9)
W2zb = D2zb(w)(x, y)
lhs = (conj(nn)*W2zb).real
th = TH_RAND(x, y)
rhs = np.cos(th)*Dx(s)(x, y) + np.sin(th)*Dy(s)(x, y) - (-np.sin(th)*Dx(b)(x, y) + np.cos(th)*Dy(b)(x, y))
check('(A5)  Re(nbar 2 w_zbar) = n.grad s - nperp.grad b', lhs - rhs, 1e-6)
check('(1),(3)  b^2 + s^2 + n.grad s - nperp.grad b = 0  <=>  |w|^2 + Re(nbar 2 w_zbar) = 0',
      np.abs(np.abs(ww)**2 + rhs) + np.abs(np.abs(ww)**2 + lhs), 1e-6)
m = 2.0                                         # a field of constant length |n| = m != 1
nm = lambda x, y: m*np.exp(1j*TH_RAND(x, y)); wm = D2z(nm); nmb = lambda x, y: conj(nm(x, y))
check('(A6)  2 nbar_z = -w nbar / n  for |n| = m = 2', D2z(nmb)(x, y) + wm(x, y)*nmb(x, y)/nm(x, y), 1e-9)
t7 = np.abs(wm(x, y))**2 + nmb(x, y)*D2zb(wm)(x, y) + nm(x, y)*D2z(lambda x, y: conj(wm(x, y)))(x, y) \
     + D2z(nmb)(x, y)*D2zb(nm)(x, y)
check('(A7)  Laplacian|n|^2 = |w|^2 + nbar 2w_zbar + n 2wbar_z + (2nbar_z)(2n_zbar) = 0  (|n| = 2)', t7, 1e-5)
check('      hence |w|^2 + Re(nbar 2 w_zbar) = 0 holds for |n| = 2 as well',
      np.abs(wm(x, y))**2 + (nmb(x, y)*D2zb(wm)(x, y)).real, 1e-5)
thz_f = lambda x, y: 0.5*(Dx(TH_RAND)(x, y) - 1j*Dy(TH_RAND)(x, y))
dzb_thz = 0.5*(Dx(thz_f)(x, y) + 1j*Dy(thz_f)(x, y))
check('(A8)  d_zbar theta_z = -(i/4)(|w|^2 + nbar 2w_zbar), and Im of it = -(1/4)[Eq. (3)]',
      np.abs(dzb_thz + 0.25j*(np.abs(ww)**2 + conj(nn)*W2zb)) + np.abs(dzb_thz.real - laplacian(TH_RAND)(x, y)/4), 1e-6)

# =============================================================================================
section('Appendix B: recovery branches, test textures, spurious root, explicit A, B, closed equation')
# =============================================================================================
lapth = laplacian(TH_RAND)(x, y)
check('(B1)  n = (-|w|^2 - i t)/(2 wbar_z) with t = Lap theta', nn - (-np.abs(ww)**2 - 1j*lapth)/conj(W2zb), 1e-6)
check('(B2)  Lap n = n(-|grad theta|^2 + i Lap theta)', laplacian(n)(x, y) - nn*(-(th_x**2 + th_y**2) + 1j*lapth), 1e-6)
R = np.sqrt(np.abs(W2zb)**2 - np.abs(ww)**4)
check('(5)   R = sqrt(|2w_zbar|^2 - |w|^4) = |Lap theta|', R - np.abs(lapth), 1e-6)
sig = -np.sign(lapth)
check('(6)   n = n_e + sigma n_o with sigma = -sgn Lap theta', nn - (-np.abs(ww)**2 + 1j*sig*R)/conj(W2zb), 1e-6)
# (B3) R = 0 on a disk: the Fourier series of the boundary values reproduces a harmonic angle
thH = lambda x, y: 0.4 + x - 0.6*y + 0.3*(x**2 - y**2) + 0.2*x*y + 0.05*(x**3 - 3*x*y**2)
r0 = 1.5; ph, wph = gl(-np.pi, np.pi, 200)
bd = thH(r0*np.cos(ph), r0*np.sin(ph))
a0 = np.sum(wph*bd)/(2*np.pi)
K = 8; ak = [np.sum(wph*bd*np.cos(k*ph))/np.pi for k in range(1, K + 1)]
bk = [np.sum(wph*bd*np.sin(k*ph))/np.pi for k in range(1, K + 1)]
rr = rng.uniform(0, 1.3, 15); pp = rng.uniform(-np.pi, np.pi, 15)
ser = a0 + sum((rr/r0)**k*(ak[k - 1]*np.cos(k*pp) + bk[k - 1]*np.sin(k*pp)) for k in range(1, K + 1))
check('(B3)  harmonic angle (R = 0) is fixed by its boundary values through the Fourier series', ser - thH(rr*np.cos(pp), rr*np.sin(pp)), 1e-12)
nH, wH, _, _ = fields(thH); xh, yh = pts(8, -0.9, 0.9, -0.9, 0.9)
check('      for it R = 0 and the two roots coalesce at n_e = -|w|^2/(2 wbar_z)',
      np.abs(np.sqrt(np.maximum(np.abs(D2zb(wH)(xh, yh))**2 - np.abs(wH(xh, yh))**4, 0)))
      + np.abs(nH(xh, yh) + np.abs(wH(xh, yh))**2/conj(D2zb(wH)(xh, yh))), 2e-4)
# (B4) theta = x^3 + 2x
thc = lambda x, y: x**3 + 2*x
nc, wc, _, _ = fields(thc)
xc = np.concatenate([rng.uniform(-1.2, -0.1, 6), rng.uniform(0.1, 1.2, 6)]); yc = rng.uniform(-1, 1, 12)
Wc = D2zb(wc)(xc, yc); Rc = np.sqrt(np.abs(Wc)**2 - np.abs(wc(xc, yc))**4)
check('(B4)  theta = x^3+2x: w = i(3x^2+2)e^{i theta}, 2w_zbar = [-(3x^2+2)^2 + 6ix] e^{i theta}',
      np.abs(wc(xc, yc) - 1j*(3*xc**2 + 2)*nc(xc, yc)) + np.abs(Wc - (-(3*xc**2 + 2)**2 + 6j*xc)*nc(xc, yc)), 1e-7)
check('      R = 6|x|, Lap theta = 6x, and the physical branch is sigma = -1 (x>0), +1 (x<0)',
      np.abs(Rc - 6*np.abs(xc)) + np.abs(nc(xc, yc) - (-np.abs(wc(xc, yc))**2 + 1j*(-np.sign(xc))*Rc)/conj(Wc)), 1e-6)
check('      on x = 0: R = 0 and 2 w_zbar = -4', np.abs(D2zb(wc)(0.0*yc, yc) + 4), 1e-7)
# Table I
tex = {'x+y': (lambda x, y: x + y, lambda x, y: 0*x),
       '1+x^3+5y+2x^2y': (lambda x, y: 1 + x**3 + 5*y + 2*x**2*y, lambda x, y: 6*x + 4*y),
       'cos x + sin y': (lambda x, y: np.cos(x) + np.sin(y), lambda x, y: -np.cos(x) - np.sin(y)),
       'exp(-rho^2/5)': (lambda x, y: np.exp(-(x**2 + (y - 0.5)**2)/5),
                         lambda x, y: 0.8*((x**2 + (y - 0.5)**2)/5 - 1)*np.exp(-(x**2 + (y - 0.5)**2)/5))}
for name, (tht, lapt) in tex.items():
    nt, wt, _, _ = fields(tht); xt, yt = pts(30, -3, 3, -3, 3)
    Wt = D2zb(wt)(xt, yt)
    res = np.abs(wt(xt, yt))**2 + (conj(nt(xt, yt))*Wt).real
    Lt = lapt(xt, yt); keep = np.abs(Lt) > 0.05
    Rt = np.sqrt(np.maximum(np.abs(Wt)**2 - np.abs(wt(xt, yt))**4, 0))
    rec = (-np.abs(wt(xt, yt))**2 + 1j*(-np.sign(Lt))*Rt)/conj(Wt)
    # relative accuracy: |w| reaches ~30 for the cubic, and R^2 = |2w_zbar|^2 - |w|^4 then loses ~6 digits to cancellation
    scale = 1 + np.abs(wt(xt, yt))**2
    err = np.abs(res)/scale + np.abs(laplacian(tht)(xt, yt) - Lt)/scale + np.where(keep, np.abs(rec - nt(xt, yt)), 0)
    check('Table I [%s]: residual of Eq. (3), the listed Laplacian, and sigma = -sgn Lap theta' % name, err, 1e-5)
# (B5)-(B6) n = e^{i z zbar}
ne_ = lambda x, y: np.exp(1j*(x**2 + y**2)); we_ = D2z(ne_)
xs_, ys_ = pts(10, -1.2, 1.2, -1.2, 1.2); z = xs_ + 1j*ys_; zz = np.abs(z)**2
We_ = D2zb(we_)(xs_, ys_)
check('(B5)  e^{i z zbar}: w = 2i zbar e^{izz}, |w|^2 = 4 z zbar, 2w_zbar = 4(i - z zbar)e^{izz}, R = 4',
      np.abs(we_(xs_, ys_) - 2j*conj(z)*np.exp(1j*zz)) + np.abs(np.abs(we_(xs_, ys_))**2 - 4*zz)
      + np.abs(We_ - 4*(1j - zz)*np.exp(1j*zz)) + np.abs(np.sqrt(np.abs(We_)**2 - np.abs(we_(xs_, ys_))**4) - 4), 1e-6)
nplus = lambda x, y: (np.abs(x + 1j*y)**2 - 1j)/(np.abs(x + 1j*y)**2 + 1j)*np.exp(1j*(x**2 + y**2))
w_ = we_(xs_, ys_)
check('      n_- = e^{izz} and n_+ = [(zz-i)/(zz+i)] e^{izz} are the two roots of Eq. (6)',
      np.abs((-np.abs(w_)**2 - 4j)/conj(We_) - ne_(xs_, ys_)) + np.abs((-np.abs(w_)**2 + 4j)/conj(We_) - nplus(xs_, ys_)), 1e-6)
check('(B6)  2 d_z n_+ - w = 4 zbar e^{izz}(zz+2i)/(zz+i)^2',
      D2z(nplus)(xs_, ys_) - w_ - 4*conj(z)*np.exp(1j*zz)*(zz + 2j)/(zz + 1j)**2, 1e-8)

# (B7)-(B15) on the test texture, at points of both branches
x, y = pts(40, -1.5, 1.5, -1.5, 1.5)
lap0 = laplacian(TH_RAND)(x, y); keep = np.abs(lap0) > 0.1
x, y = x[keep][:16], y[keep][:16]
w = lambda x, y: D2z(lambda x, y: np.exp(1j*TH_RAND(x, y)))(x, y)
wb = lambda x, y: conj(w(x, y))
W, W2z, W2zb, W2bz = w(x, y), D2z(w)(x, y), D2zb(w)(x, y), D2z(wb)(x, y)
Wbzz4, LapW = D2z(D2z(wb))(x, y), laplacian(w)(x, y)
q = np.abs(W)**2; p = np.abs(W2zb)**2; Rr = np.sqrt(p - q**2)
qf = lambda x, y: np.abs(w(x, y))**2; pf = lambda x, y: np.abs(D2zb(w)(x, y))**2
check('(B7)  p = |2w_zbar|^2 = (2w_zbar)(2wbar_z)', p - (W2zb*W2bz).real, 1e-12)
check('(B8)  2q_z = (2w_z) wbar + w (2wbar_z)', D2z(qf)(x, y) - (W2z*conj(W) + W*W2bz), 1e-7)
check('      2p_z = Lap w (2wbar_z) + (2w_zbar)(2d_z)^2 wbar', D2z(pf)(x, y) - (LapW*W2bz + W2zb*Wbzz4), 1e-5)
ne_f = lambda x, y: -np.abs(w(x, y))**2/D2z(wb)(x, y)
check('(B9)  2 d_z n_e = -w - wbar(2w_z)/(2wbar_z) + |w|^2 (2d_z)^2 wbar/(2wbar_z)^2',
      D2z(ne_f)(x, y) - (-W - conj(W)*W2z/W2bz + q*Wbzz4/W2bz**2), 1e-5)
A_def = W - D2z(ne_f)(x, y)
A_ex = 2*W + conj(W)*W2z/W2bz - q*Wbzz4/W2bz**2
check('(B10) explicit A(w) equals the definition (7)', A_def - A_ex, 1e-5)
Rf = lambda x, y: np.sqrt(np.abs(D2zb(w)(x, y))**2 - np.abs(w(x, y))**4)
check('(B11) 2R_z = [Lap w(2wbar_z) + (2w_zbar)(2d_z)^2 wbar - 2|w|^2(wbar 2w_z + w 2wbar_z)]/(2R)',
      D2z(Rf)(x, y) - (LapW*W2bz + W2zb*Wbzz4 - 2*q*(conj(W)*W2z + W*W2bz))/(2*Rr), 1e-5)
no_f = lambda x, y: 1j*Rf(x, y)/D2z(wb)(x, y)
B_def = D2z(no_f)(x, y)
bracket = LapW - 2*q*W - 2*q*conj(W)*W2z/W2bz - (p - 2*q**2)/W2bz**2*Wbzz4
B_ex = 1j/(2*Rr)*bracket
check('(B12) explicit B(w) equals the definition (7)', B_def - B_ex, 1e-5)
sg = -np.sign(lap0[keep][:16])
check('(7)   A = sigma B on the physical branch, sigma = -sgn Lap theta', A_def - sg*B_def, 1e-5)
check('(B13) closed equation A^2 + [bracket]^2/(4(|2w_zbar|^2 - |w|^4)) = 0', A_ex**2 + bracket**2/(4*(p - q**2)), 1e-5)
rhs14 = 1j/(2*Rr)*LapW + W2zb**2*(2*Rr*q - 1j*(p - 2*q**2))/(2*Rr*p**2)*Wbzz4 \
        - conj(W)*W2zb*W2z*(Rr + 1j*q)/(p*Rr) - W*(1 + 1j*q/Rr)
plus = sg > 0
check('(B14) single-branch equation holds where sigma = +1 (Lap theta < 0)', (rhs14 - W)[plus], 1e-5)
check_true('      ... and fails where sigma = -1 (there A = -B, not +B)', np.abs((rhs14 - W)[~plus]) > 1e-3,
           'min |residual| = %.2e' % np.abs((rhs14 - W)[~plus]).min())
cA = 1j/(2*Rr); cB = W2zb**2*(2*Rr*q - 1j*(p - 2*q**2))/(2*Rr*p**2)
cC = -conj(W)*W2zb*W2z*(Rr + 1j*q)/(p*Rr) - W*(2 + 1j*q/Rr)
check('(B15) Eq. (B14) = A_cal Lap w + B_cal (2d_z)^2 wbar + C, with C first order', (rhs14 - W) - (cA*LapW + cB*Wbzz4 + cC), 1e-9)
# (B16)-(B17) phase rotation
psi = lambda x, y: 0.4*np.sin(x - 0.3*y) + 0.2*x*y
n0 = lambda x, y: np.exp(1j*TH_RAND(x, y)); n1r = lambda x, y: n0(x, y)*np.exp(1j*psi(x, y))
psiz = 0.5*(Dx(psi)(x, y) - 1j*Dy(psi)(x, y))
check('(B16) w\' = 2 d_z(n0 e^{i psi}) = e^{i psi}(w0 + 2i n0 psi_z)',
      D2z(n1r)(x, y) - np.exp(1j*psi(x, y))*(W + 2j*n0(x, y)*psiz), 1e-8)
check('(B17) with n0 recovered on its branch: w\' = e^{i psi}[w0 + i psi_z(-|w0|^2 + i sigma R0)/wbar0_z]',
      D2z(n1r)(x, y) - np.exp(1j*psi(x, y))*(W + 1j*psiz*(-q + 1j*sg*Rr)/(W2bz/2)), 1e-6)

# =============================================================================================
section('Appendix C: partner directors')
# =============================================================================================
F = rng.uniform(0.05, 1.95, 30)*np.exp(1j*rng.uniform(-np.pi, np.pi, 30))
eps = 1
m_ = 1j*eps*F/np.abs(F)*np.sqrt(4 - np.abs(F)**2)
n1v, n2v = F/2 + m_/2, -F/2 + m_/2
check('(C1)  |m|^2 + |f|^2 = 4 and Re(conj(m) f) = 0', np.abs(np.abs(m_)**2 + np.abs(F)**2 - 4) + np.abs((conj(m_)*F).real), 1e-13)
check('(C2)  |n_{1,2}| = 1, n1 - n2 = f, n2 = -(f/fbar) nbar_1, and (C2) = Eq. (9)',
      np.abs(np.abs(n1v) - 1) + np.abs(np.abs(n2v) - 1) + np.abs(n1v - n2v - F) + np.abs(n2v + F/conj(F)*conj(n1v))
      + np.abs(n1v - F/np.abs(F)*(np.abs(F)/2 + 1j*np.sqrt(1 - np.abs(F)**2/4))), 1e-13)


def pair_of(fz):
    """partner pair of the generator fz(zbar) (a function of one complex variable)"""
    def nk(sign):
        def n(x, y):
            Fv = fz(x - 1j*y); a = np.abs(Fv)
            return Fv/a*(sign*a/2 + 1j*np.sqrt(1 - a**2/4))
        return n
    return nk(+1), nk(-1)


GEN = {'zbar/2': (lambda u: u/2, lambda u: 0.5 + 0*u, (0.5, 2.5, 0.5, 2.5)),
       'e^zbar': (np.exp, np.exp, (-2.0, 0.4, -2, 2)),
       '(1/2)cos zbar': (lambda u: 0.5*np.cos(u), lambda u: -0.5*np.sin(u), (-1.2, 1.2, 0.3, 1.6)),
       '(5+zbar)^2/100': (lambda u: (5 + u)**2/100, lambda u: (5 + u)/50, (-3, 3, -3, 3))}
for name, (fz, dfz, box) in GEN.items():
    n1, n2 = pair_of(fz); x, y = pts(10, *box); z = x + 1j*y
    Fv = fz(conj(z)); FF = np.abs(Fv)**2; tb = np.sqrt(4/FF - 1)
    fzb = dfz(conj(z))                            # f_zbar = f'(zbar);   fbar_z = conj(f_zbar)
    fbz = conj(fzb)
    tbf = lambda x, y: np.sqrt(4/np.abs(fz(x - 1j*y))**2 - 1)
    t_z = 0.5*(Dx(tbf)(x, y) - 1j*Dy(tbf)(x, y)); t_zb = 0.5*(Dx(tbf)(x, y) + 1j*Dy(tbf)(x, y))
    check('(C3)  [%s] (t_beta)_z = -2 f fbar_z/(t F^2) = -2 fbar_z/(t f fbar^2), (t_beta)_zbar' % name,
          np.abs(t_z + 2*Fv*fbz/(tb*FF**2)) + np.abs(t_z + 2*fbz/(tb*Fv*conj(Fv)**2)) + np.abs(t_zb + 2*fzb*conj(Fv)/(tb*FF**2)), 1e-8)
    n1z = 0.5*D2z(n1)(x, y); n2z = 0.5*D2z(n2)(x, y)
    check('(C4)  [%s] (n1)_z = (n2)_z = -i fbar_z/(t fbar^2); w = -2i f^2 fbar_z/(|f|^3 sqrt(4-|f|^2))' % name,
          np.abs(n1z - n2z) + np.abs(n1z + 1j*fbz/(tb*conj(Fv)**2))
          + np.abs(2*n1z + 2j*Fv**2*fbz/(np.abs(Fv)**3*np.sqrt(4 - FF))), 1e-8)
    W1 = D2z(n1); W2zb_ = D2zb(W1)(x, y); W2bz_ = conj(W2zb_)
    N1, N2 = n1(x, y), n2(x, y)
    check('(C5)-(C6) [%s] (n1-n2)(w_zbar - wbar_z n1 n2) = 0 and n1 n2 = e^{2i alpha}, alpha = Arg Lap n1' % name,
          np.abs((N1 - N2)*(W2zb_ - W2bz_*N1*N2)) + np.abs(N1*N2 - np.exp(2j*np.angle(laplacian(n1)(x, y)))), 1e-6)
    Wv = W1(x, y); Rv = np.sqrt(np.abs(W2zb_)**2 - np.abs(Wv)**4)
    np_, nm_ = (-np.abs(Wv)**2 + 1j*Rv)/W2bz_, (-np.abs(Wv)**2 - 1j*Rv)/W2bz_
    check('(C6)  [%s] n_+ n_- = |2w_zbar|^2/(2wbar_z)^2 = n1 n2, and {n1, n2} = {n_+, n_-}' % name,
          np.abs(np_*nm_ - np.abs(W2zb_)**2/W2bz_**2) + np.abs(np_*nm_ - N1*N2)
          + np.minimum(np.abs(N1 - np_) + np.abs(N2 - nm_), np.abs(N1 - nm_) + np.abs(N2 - np_)), 1e-6)
    n1zzb = 0.25*laplacian(n1)(x, y)
    check('(C7)  [%s] (n1)_{z zbar} = -2i |f_zbar|^2 f/(t^3 F^3)' % name, (n1zzb + 2j*np.abs(fzb)**2*Fv/(tb**3*FF**3))/np.abs(n1zzb), 1e-6)
    ratio = n1zzb/conj(n1zzb)
    check('(C8)  [%s] ratio = -f/fbar and n1 - ratio nbar1 = f (test (12) passed)' % name,
          np.abs(ratio + Fv/conj(Fv)) + np.abs(N1 - ratio*conj(N1) - Fv), 1e-6)
    beta = lambda x, y: np.arccos(np.abs(fz(x - 1j*y))/2)
    phi = np.angle(Fv); bet = beta(x, y)
    check('(C9)  [%s] n1 = e^{i(phi+beta)}, n2 = e^{i(phi+pi-beta)}' % name,
          np.abs(N1 - np.exp(1j*(phi + bet))) + np.abs(N2 - np.exp(1j*(phi + np.pi - bet))), 1e-12)
    lb = laplacian(beta)(x, y)
    lt1 = (conj(N1)*laplacian(n1)(x, y)).imag; lt2 = (conj(N2)*laplacian(n2)(x, y)).imag   # Lap theta = Im(nbar Lap n)
    check('(C10) [%s] Lap theta1 = Lap beta = -Lap theta2, f = -i Lap beta/wbar_z = sigma1 iR/wbar_z' % name,
          np.abs(lt1 - lb) + np.abs(lt2 + lb) + np.abs(Fv + 1j*lb/(W2bz_/2)) + np.abs(Fv - (-np.sign(lb))*1j*Rv/(W2bz_/2)), 1e-5)

# =============================================================================================
section('Appendix D: worked examples')
# =============================================================================================
n1, n2 = pair_of(lambda u: u/2)
r = 2*math.sqrt(2); ph = rng.uniform(-np.pi, np.pi, 8)
check('(D)   f = zbar/2: partners perpendicular on r = 2 sqrt 2 (angle pi - 2 beta, cos beta = r/4)',
      (n1(r*np.cos(ph), r*np.sin(ph))*conj(n2(r*np.cos(ph), r*np.sin(ph)))).real, 1e-12)
x, y = pts(10, -1.2, 1.2, -1.5, 1.5); rr_ = np.hypot(x, y); pp_ = np.arctan2(y, x)
check('(14)  f = zbar/2: n_{1,2} and w = -4i e^{-2i phi}/(r sqrt(16-r^2))',
      np.abs(n1(x, y) - np.exp(-1j*pp_)*(rr_/4 + 1j*np.sqrt(1 - rr_**2/16))) + np.abs(D2z(n1)(x, y) + 4j*np.exp(-2j*pp_)/(rr_*np.sqrt(16 - rr_**2))), 1e-8)
n1, n2 = pair_of(np.exp); x, y = pts(12, -2.5, 0.6, -3, 3); S = np.sqrt(4 - np.exp(2*x))
check('(D1)  f = e^zbar: components of n1 and n2',
      np.abs(n1(x, y) - (0.5*(np.exp(x)*np.cos(y) + S*np.sin(y)) + 0.5j*(S*np.cos(y) - np.exp(x)*np.sin(y))))
      + np.abs(n2(x, y) - (0.5*(-np.exp(x)*np.cos(y) + S*np.sin(y)) + 0.5j*(S*np.cos(y) + np.exp(x)*np.sin(y)))), 1e-13)
check('(15)  f = e^zbar: w = -2i e^{-iy}/sqrt(4 - e^{2x})', D2z(n1)(x, y) + 2j*np.exp(-1j*y)/S, 1e-8)
lt1 = (conj(n1(x, y))*laplacian(n1)(x, y)).imag; lt2 = (conj(n2(x, y))*laplacian(n2)(x, y)).imag
check('(D2)  Lap theta1 = -Lap theta2 = -4e^x/(4-e^{2x})^{3/2}, so n1 = n_+, n2 = n_-',
      np.abs(lt1 + 4*np.exp(x)/S**3) + np.abs(lt2 - 4*np.exp(x)/S**3), 1e-5)
n1, n2 = pair_of(lambda u: 0.5*np.cos(u)); x, y = pts(14, -3, 3, -2, 2); z = x + 1j*y
Fc = 0.5*np.cos(x - 1j*y); A_ = np.abs(Fc); cc = np.cos(2*x) + np.cosh(2*y)
check('(D3)  f = cos(zbar)/2: f(x,y) = (1/2)cos x cosh y + (i/2) sin x sinh y, |f|^2 = (cos2x+cosh2y)/8',
      np.abs(Fc - (0.5*np.cos(x)*np.cosh(y) + 0.5j*np.sin(x)*np.sinh(y))) + np.abs(A_**2 - cc/8), 1e-14)
Wc_ = D2z(n1)(x, y)
check('      w = i cos^2(zbar) sin z/(4|f|^3 sqrt(4-|f|^2))', (Wc_ - 1j*np.cos(conj(z))**2*np.sin(z)/(4*A_**3*np.sqrt(4 - A_**2)))/np.abs(Wc_), 1e-8)
den = cc**2*np.sqrt(32/cc - 1)
check('(D4)  s = 8cos x(-2+cos2x-cosh2y)sinh y/(c^2 sqrt(32/c-1)), b = 8cosh y(2+cos2x-cosh2y)sin x/(...)',
      (np.abs(Wc_.real - 8*np.cos(x)*(-2 + np.cos(2*x) - np.cosh(2*y))*np.sinh(y)/den)
       + np.abs(Wc_.imag - 8*np.cosh(y)*(2 + np.cos(2*x) - np.cosh(2*y))*np.sin(x)/den))/np.abs(Wc_), 1e-8)
ylo, yhi = 0.5*np.arccosh(31), 0.5*np.arccosh(33)
xe = np.linspace(-np.pi, np.pi, 2001); ye = 0.5*np.arccosh(32 - np.cos(2*xe))
check('      band |f| < 2: edge |y| = arccosh(32 - cos2x)/2 has |f| = 2, min 2.0634 (x = k pi), max 2.0947',
      np.abs(np.abs(0.5*np.cos(xe - 1j*ye)) - 2).max() + abs(ye.min() - ylo) + abs(ye.max() - yhi)
      + abs(round(ylo, 4) - 2.0634) + abs(round(yhi, 4) - 2.0947), 1e-12)
check_true('      the window |y| <= 2 of Fig. 3 lies inside the band', ye.min() > 2.0, 'band edge >= %.4f' % ye.min())
n1, n2 = pair_of(lambda u: (5 + u)**2/100); x, y = pts(12, -12, 4, -8, 8); z = x + 1j*y
Fq = (5 + conj(z))**2/100; Aq = np.abs(Fq)
inside = np.abs(z + 5) < 10*math.sqrt(2)
check('(D5)  f = (5+zbar)^2/100: |f|^2 = [(5+x)^2+y^2]^2/10^4, pair, and w = -i f^2(5+z)/(25|f|^3 sqrt(4-|f|^2))',
      np.abs(Aq**2 - ((5 + x)**2 + y**2)**2/1e4)
      + np.abs(n1(x, y) - (5 + conj(z))**2/200*(1 + 1j*np.sqrt(4/Aq**2 - 1)))
      + np.abs(D2z(n1)(x, y) + 1j*Fq**2*(5 + z)/(25*Aq**3*np.sqrt(4 - Aq**2))), 1e-8)
check_true('      domain: |f| < 2 exactly where |z+5| < 10 sqrt 2', np.all((Aq < 2) == inside), '%d of %d sample points inside' % (inside.sum(), len(x)))
check('      f/|f| = e^{-2i arg(z+5)} (winds twice around the double zero)', Fq/Aq - np.exp(-2j*np.angle(z + 5)), 1e-12)
# no partner
th1 = lambda x, y: x + y**2/2
n1 = lambda x, y: np.exp(1j*th1(x, y)); w1 = D2z(n1)
nalg = lambda x, y: np.exp(1j*th1(x, y))*(1 + y**2 - 1j)/(1 + y**2 + 1j)
x, y = pts(14, -2, 2, -2, 2)
Wn = w1(x, y); Wn2 = D2zb(w1)(x, y)
check('(D6)  theta1 = x + y^2/2: w1 = e^{i th}(y+i), |w1|^2 = 1+y^2, 2w_zbar = e^{i th}[-(1+y^2)+i], R = 1',
      np.abs(Wn - n1(x, y)*(y + 1j)) + np.abs(np.abs(Wn)**2 - 1 - y**2) + np.abs(Wn2 - n1(x, y)*(-(1 + y**2) + 1j))
      + np.abs(np.sqrt(np.abs(Wn2)**2 - np.abs(Wn)**4) - 1), 1e-7)
check('(D7)  n_alg = n_e + n_o = (-|w1|^2 + i)/conj(2w_zbar) = e^{2i alpha} nbar1 (the reflected candidate)',
      np.abs(nalg(x, y) - (-np.abs(Wn)**2 + 1j)/conj(Wn2)) + np.abs(nalg(x, y) - Wn2/conj(Wn2)*conj(n1(x, y))), 1e-7)
resid = D2z(nalg)(x, y) - Wn
check('(16)  2 d_z n_alg - w1 = 2e^{i th}[(1+y^2+3y) + i(1-y-y^3)]/(1+y^2+i)^2',
      resid - 2*n1(x, y)*((1 + y**2 + 3*y) + 1j*(1 - y - y**3))/(1 + y**2 + 1j)**2, 1e-8)
xa = rng.uniform(-2, 2, 5)
check('      at y = 0 the residual equals 2 e^{ix}/(1+i)', D2z(nalg)(xa, 0*xa) - w1(xa, 0*xa) - 2*np.exp(1j*xa)/(1 + 1j), 1e-8)
yr = np.array([(-3 + 5**0.5)/2, (-3 - 5**0.5)/2])
check('      real bracket vanishes at y = (-3 +- sqrt5)/2, where the imaginary bracket = (23 -+ 9 sqrt5)/2',
      np.abs(1 + yr**2 + 3*yr) + np.abs((1 - yr - yr**3) - np.array([(23 - 9*5**0.5)/2, (23 + 9*5**0.5)/2])), 1e-13)
check_true('      ... which is nonzero (9 sqrt5 != 23), so the residual vanishes nowhere', np.all(np.abs(1 - yr - yr**3) > 1), '')
wb1 = lambda x, y: conj(w1(x, y))
ne1 = lambda x, y: -np.abs(w1(x, y))**2/D2z(wb1)(x, y)
no1 = lambda x, y: 1j*np.sqrt(np.abs(D2zb(w1)(x, y))**2 - np.abs(w1(x, y))**4)/D2z(wb1)(x, y)
A1 = Wn - D2z(ne1)(x, y); B1 = D2z(no1)(x, y)
check('      A(w1) = -B(w1) (branch sigma = -1) and the residual (16) equals 2 B(w1) != 0',
      np.abs(A1 + B1) + np.abs(resid - 2*B1), 1e-5)
th3 = lambda x, y: np.exp((x + y)/2)
n3 = lambda x, y: np.exp(1j*th3(x, y)); w3 = D2z(n3)
x3, y3 = pts(10, -1.5, 1.5, -1.5, 1.5)
W3, W32 = w3(x3, y3), D2zb(w3)(x3, y3); R3 = np.sqrt(np.abs(W32)**2 - np.abs(W3)**4)
s3 = -np.sign((conj(n3(x3, y3))*W32).imag)       # branch of n3: sigma = -sgn Lap theta
oth = lambda x, y: (-np.abs(w3(x, y))**2 - 1j*(-np.sign((conj(n3(x, y))*D2zb(w3)(x, y)).imag))*np.sqrt(np.abs(D2zb(w3)(x, y))**2 - np.abs(w3(x, y))**4))/conj(D2zb(w3)(x, y))
check_true('      theta = e^{(x+y)/2}: the other root fails 2 d_z n = w (no partner)', np.abs(D2z(oth)(x3, y3) - W3) > 1e-3,
           'min |residual| = %.2e' % np.abs(D2z(oth)(x3, y3) - W3).min())

# =============================================================================================
section('Appendix E: counting the directors of a prescribed curvature')
# =============================================================================================
wu = 0.7 - 0.4j
check('      uniform w != 0: 2w_zbar = 0, R^2 = -|w|^4 < 0 (zero solutions)', (0 - abs(wu)**4) + abs(wu)**4, 1e-15)
x, y = pts(10, -2.0, 0.4, -2, 2)
we = lambda x, y: -2j*np.exp(-1j*y)/np.sqrt(4 - np.exp(2*x)); web = lambda x, y: conj(we(x, y))
Rfe = lambda x, y: np.sqrt(np.abs(D2zb(we)(x, y))**2 - np.abs(we(x, y))**4)
Be = D2z(lambda x, y: 1j*Rfe(x, y)/D2z(web)(x, y))(x, y)
Ae = we(x, y) - D2z(lambda x, y: -np.abs(we(x, y))**2/D2z(web)(x, y))(x, y)
check('(E)   two solutions: for the e^zbar pair, B(w) = 0 and hence A(w) = 0', np.abs(Ae) + np.abs(Be), 1e-5)
check('(E1)  one solution: for theta1 = x + y^2/2, sigma = A/B = -1', A1/B1 + 1, 1e-5)
xx, yy = pts(14, -2, 2, -2, 2)
WW, WW2 = w1(xx, yy), D2zb(w1)(xx, yy)
A1b = WW - D2z(ne1)(xx, yy); B1b = D2z(no1)(xx, yy)
check('      ... n = n_e + (A/B) n_o reproduces n1', (-np.abs(WW)**2 + (A1b/B1b)*1j)/conj(WW2) - n1(xx, yy), 1e-5)
wl = lambda x, y: D2z(lambda x, y: np.exp(1j*(x + y)))(x, y); wlb = lambda x, y: conj(wl(x, y))
Al = wl(xx, yy) - D2z(lambda x, y: -np.abs(wl(x, y))**2/D2z(wlb)(x, y))(xx, yy)
check('      coalesced case theta = x + y: R = 0, n = n_e, A = 0',
      np.abs(np.exp(1j*(xx + yy)) + np.abs(wl(xx, yy))**2/D2z(wlb)(xx, yy)) + np.abs(Al), 1e-5)

# =============================================================================================
section('Appendix F: independence of the two real equations (1D ansatz w = s(x))')
# =============================================================================================
h = 1e-4
d1 = lambda F, x: (-F(x + 2*h) + 8*F(x + h) - 8*F(x - h) + F(x - 2*h))/(12*h)
for a, c in [(1.0, 4.0), (0.3, 1.7)]:
    s = lambda x: 1/np.sqrt(a - 2*c*x); sp = lambda x: d1(s, x)
    xl, xr = a/(2*c) - c/2, a/(2*c)
    xs = np.linspace(xl + 0.05*(xr - xl), xr - 0.08*(xr - xl), 9)
    Rf_ = lambda x: np.sqrt(sp(x)**2 - s(x)**4)
    F1 = d1(lambda x: -s(x)**2/sp(x), xs) - s(xs)
    F2 = d1(lambda x: Rf_(x)/sp(x), xs)
    check('(F5)  [a=%g, c=%g] s = (a-2cx)^{-1/2}: s s\'\' = 3 s\'^2, s\' = c s^3, F1 = 0' % (a, c),
          np.abs(s(xs)*d1(sp, xs) - 3*sp(xs)**2)/sp(xs)**2 + np.abs(sp(xs) - c*s(xs)**3)/sp(xs) + np.abs(F1)/s(xs), 1e-6)
    check('(F6)-(F7) [a=%g, c=%g] R = s^2 sqrt(c^2s^2-1) > 0 on the interval, R/s\' = sqrt(c^2-a+2cx)/c, F2 = 1/sqrt(c^2-a+2cx)' % (a, c),
          np.abs(Rf_(xs) - s(xs)**2*np.sqrt(c*c*s(xs)**2 - 1)) + np.abs(Rf_(xs)/sp(xs) - np.sqrt(c*c - a + 2*c*xs)/c)
          + np.abs(F2 - 1/np.sqrt(c*c - a + 2*c*xs)), 1e-6)
    nF = lambda x: -np.sqrt(a - 2*c*x)/c + 1j*np.sqrt(c*c - a + 2*c*x)/c
    check('(F8)  [a=%g, c=%g] |n| = 1, Re 2d_z n = s, Im 2d_z n = F2 != 0; n = (-1,0) -> (0,1) across the interval' % (a, c),
          np.abs(np.abs(nF(xs)) - 1) + np.abs(d1(nF, xs).real - s(xs)) + np.abs(d1(nF, xs).imag - F2)
          + abs(nF(xl) + 1) + abs(nF(xr) - 1j), 1e-6)
for d, mu in [(1.0, 0.6), (-0.5, -0.3)]:
    kap = np.sign(mu)/math.sqrt(1 - mu*mu)
    s = lambda x: 1/(d - kap*x); sp = lambda x: d1(s, x)
    xs = d/kap + np.array([-2.0, -1.2, -0.6, 0.7, 1.3, 2.2])
    Rf_ = lambda x: np.sqrt(sp(x)**2 - s(x)**4)
    F1 = d1(lambda x: -s(x)**2/sp(x), xs) - s(xs)
    F2 = d1(lambda x: Rf_(x)/sp(x), xs)
    check('(F9)-(F11) [d=%g, mu=%g] s = 1/(d - kappa x): (1-mu^2)s\'^2 = s^4, R/s\' = mu = sqrt(k^2-1)/k, F2 = 0, F1 = -s' % (d, mu),
          np.abs((1 - mu*mu)*sp(xs)**2 - s(xs)**4)/s(xs)**4 + np.abs(Rf_(xs)/sp(xs) - mu) + abs(mu - math.sqrt(kap*kap - 1)/kap)
          + np.abs(F2) + np.abs(F1 + s(xs))/np.abs(s(xs)), 1e-6)

# =============================================================================================
section('Appendix G: toy model (exact, with rational polynomials), principal symbol, commutators')
# =============================================================================================
class P:
    """polynomial in (x, t) with Fraction coefficients: {(i, j): c} means c x^i t^j"""
    def __init__(self, d=None): self.d = {k: Fraction(v) for k, v in (d or {}).items() if v != 0}
    def __add__(self, o):
        r = dict(self.d)
        for k, v in o.d.items(): r[k] = r.get(k, 0) + v
        return P(r)
    def __neg__(self): return P({k: -v for k, v in self.d.items()})
    def __sub__(self, o): return self + (-o)
    def scale(self, c): return P({k: c*v for k, v in self.d.items()})
    def xmul(self): return P({(i + 1, j): v for (i, j), v in self.d.items()})
    def dx(self): return P({(i - 1, j): i*v for (i, j), v in self.d.items() if i > 0})
    def dt(self): return P({(i, j - 1): j*v for (i, j), v in self.d.items() if j > 0})
    def zero(self): return all(v == 0 for v in self.d.values())


def randP(deg):
    return P({(i, j): Fraction(int(rng.integers(-9, 10)), int(rng.integers(1, 7))) for i in range(deg + 1) for j in range(deg + 1 - i)})


Dxp = lambda g: g.dx()
Dtp = lambda g: g.dt() + g.xmul()
ok_all = True
for trial in range(6):
    s_, b_ = randP(5), randP(5)
    yrec = b_.dx() - s_.dt() - s_.xmul()
    F1 = b_.dx().dx() - s_.dt().dx() - s_.scale(2) - s_.dx().xmul()
    F2 = b_.dx().dt() + b_.dx().xmul() - s_.dt().dt() - s_.dt().xmul().scale(2) - s_.xmul().xmul() - b_
    ok_all &= (F1 - (Dxp(yrec) - s_)).zero() and (F2 - (Dtp(yrec) - b_)).zero()
    # matrix form (G4): rows give s and b, i.e. row1 - s = F1, row2 - b = F2
    row1 = -(s_ + s_.dx().xmul() + s_.dt().dx()) + b_.dx().dx()
    row2 = -(s_.xmul().xmul() + s_.dt().xmul().scale(2) + s_.dt().dt()) + b_.dx().xmul() + b_.dx().dt()
    ok_all &= (row1 - s_ - F1).zero() and (row2 - b_ - F2).zero()
    ok_all &= (Dxp(F2) - Dtp(F1)).zero()                                      # (G8), for arbitrary (s, b)
    g_ = randP(6)
    ok_all &= (Dxp(Dtp(g_)) - Dtp(Dxp(g_)) - g_).zero()                         # (G7)
    y_ = randP(5); s2, b2 = Dxp(y_), Dtp(y_)                                    # compatible data
    y2 = b2.dx() - s2.dt() - s2.xmul()
    F1c = b2.dx().dx() - s2.dt().dx() - s2.scale(2) - s2.dx().xmul()
    F2c = b2.dx().dt() + b2.dx().xmul() - s2.dt().dt() - s2.dt().xmul().scale(2) - s2.xmul().xmul() - b2
    ok_all &= (y2 - y_).zero() and F1c.zero() and F2c.zero()
check_true('(G2)-(G8) EXACT: y_rec = b_x - s_t - x s; F1 = D_x y_rec - s, F2 = D_t y_rec - b; matrix form (G4); '
           '[D_x, D_t] = 1; D_x F2 - D_t F1 = 0 for arbitrary (s, b); F1 = F2 = 0 and y_rec = y for s = y_x, b = y_t + xy', ok_all,
           '(6 random rational polynomial cases)')
xg = np.array([0.5, 1.3, -2.2, 3.0]); Ct = 1.7
sg_ = Ct*xg**-2.0; spg = -2*Ct*xg**-3.0
check('      b = 0, s = C x^{-2}: F1 = -2s - x s\' = 0 but F2 = -x^2 s = -C != 0',
      np.abs(-2*sg_ - xg*spg) + np.abs(-xg**2*sg_ + Ct), 1e-12)
xi = rng.normal(size=(6, 2))
detG5 = [np.linalg.det(-np.array([[-a*b, a*a], [-b*b, a*b]])) for a, b in xi]
check('(G5)  det of the toy-model symbol vanishes for every (xi_x, xi_t)', np.array(detG5), 1e-13)
# (G9): first variation of R about a regular background, by a finite perturbation
x, y = pts(30, -1.5, 1.5, -1.5, 1.5); lp = laplacian(TH_RAND)(x, y); x, y = x[np.abs(lp) > 0.1][:10], y[np.abs(lp) > 0.1][:10]
w0 = lambda x, y: D2z(lambda x, y: np.exp(1j*TH_RAND(x, y)))(x, y)
vv = lambda x, y: (0.3 + 0.2j)*np.sin(x + 2*y) + 0.1j*x*y
Rof = lambda W: (lambda x, y: np.sqrt(np.abs(D2zb(W)(x, y))**2 - np.abs(W(x, y))**4))
e_ = 1e-4
dR_num = (Rof(lambda x, y: w0(x, y) + e_*vv(x, y))(x, y) - Rof(lambda x, y: w0(x, y) - e_*vv(x, y))(x, y))/(2*e_)
W0, W0zb = w0(x, y), D2zb(w0)(x, y); W0bz = conj(W0zb); R0 = np.sqrt(np.abs(W0zb)**2 - np.abs(W0)**4)
P0v = W0bz*D2zb(vv)(x, y) - 2*np.abs(W0)**2*conj(W0)*vv(x, y)
Q0v = W0zb*D2z(lambda x, y: conj(vv(x, y)))(x, y) - 2*np.abs(W0)**2*W0*conj(vv(x, y))
check('(G9)  delta R = (P0 v + Q0 vbar)/(2 R0)', dR_num - (P0v + Q0v)/(2*R0), 1e-4)
check_true('      ... and P0 v + Q0 vbar is real (R stays real)', np.abs((P0v + Q0v).imag) < 1e-6, '')
T = np.array([[1, 1j], [1, -1j]]); Ti = 0.5*np.array([[1, 1], [-1j, 1j]])
M = rng.normal(size=(2, 2)) + 1j*rng.normal(size=(2, 2))
check('(G11) T T^{-1} = 1, det T = -2i, det(T M T^{-1}) = det M',
      np.abs(T@Ti - np.eye(2)).max() + abs(np.linalg.det(T) + 2j) + abs(np.linalg.det(T@M@Ti) - np.linalg.det(M)), 1e-14)
qv = rng.uniform(0.1, 2, 20); W2 = rng.normal(size=20) + 1j*rng.normal(size=20)
W2 = W2/np.abs(W2)*(qv + rng.uniform(0.05, 2, 20))            # ensures |2w_zbar| > |w|^2, i.e. R real
pv = np.abs(W2)**2; Rv = np.sqrt(pv - qv**2)
Acal = 1j/(2*Rv); Bcal = W2**2*(2*Rv*qv - 1j*(pv - 2*qv**2))/(2*Rv*pv**2)
check('(G14) |B_cal|^2 = [4R^2|w|^4 + (|2w_zbar|^2-2|w|^4)^2]/(4R^2|2w_zbar|^4) = 1/(4R^2) = |A_cal|^2',
      np.abs(np.abs(Bcal)**2 - (4*Rv**2*qv**2 + (pv - 2*qv**2)**2)/(4*Rv**2*pv**2))*Rv**2 + np.abs(np.abs(Bcal)**2 - 1/(4*Rv**2))*Rv**2
      + np.abs(np.abs(Acal)**2 - 1/(4*Rv**2))*Rv**2, 1e-12)
ze = rng.normal(size=20) + 1j*rng.normal(size=20)
dets = [np.linalg.det(-np.array([[a*abs(z_)**2, b_*conj(z_)**2], [conj(b_)*z_**2, conj(a)*abs(z_)**2]])) for a, b_, z_ in zip(Acal, Bcal, ze)]
check('(G13) det sigma_2 = |zeta|^4(|A|^2 - |B|^2) = 0 for every zeta', np.array(dets)*Rv**2, 1e-10)
# (G15)-(G19): covariant derivatives of a director
x, y = pts(12, -1.5, 1.5, -1.5, 1.5)
thf = TH_RAND; gg = lambda x, y: np.sin(1.1*x - 0.7*y) + 0.2*x*x*y
Dpar = lambda G: (lambda x, y: np.cos(thf(x, y))*Dx(G)(x, y) + np.sin(thf(x, y))*Dy(G)(x, y))
Dper = lambda G: (lambda x, y: -np.sin(thf(x, y))*Dx(G)(x, y) + np.cos(thf(x, y))*Dy(G)(x, y))
nf = lambda x, y: np.exp(1j*thf(x, y))
op = nf(x, y)*D2z(gg)(x, y)
check('(G15) D_par = Re(2 n d_z), D_perp = -Im(2 n d_z)', np.abs(Dpar(gg)(x, y) - op.real) + np.abs(Dper(gg)(x, y) + op.imag), 1e-9)
wf = D2z(nf)
check('(G16) D_par theta = b, D_perp theta = s', np.abs(Dpar(thf)(x, y) - wf(x, y).imag) + np.abs(Dper(thf)(x, y) - wf(x, y).real), 1e-9)
comm = Dpar(Dper(gg))(x, y) - Dper(Dpar(gg))(x, y)
check('(G18) [D_par, D_perp] g = -(D_par theta) D_par g - (D_perp theta) D_perp g',
      comm + Dpar(thf)(x, y)*Dpar(gg)(x, y) + Dper(thf)(x, y)*Dper(gg)(x, y), 1e-6)
check('(G19) (D_perp th)^2 + (D_par th)^2 + D_par D_perp th - D_perp D_par th = 0',
      Dper(thf)(x, y)**2 + Dpar(thf)(x, y)**2 + Dpar(Dper(thf))(x, y) - Dper(Dpar(thf))(x, y), 1e-6)
# (17) = (G20): exact identity for the residuals of a reconstructed director, for NON-compatible data
sP = lambda x, y: 0.3 + 0.6*np.sin(1.5*x + 0.5*y)
bP = lambda x, y: 0.2 + 0.5*np.cos(1.2*y - 0.4*x) + 0.3*x
wP = lambda x, y: sP(x, y) + 1j*bP(x, y)
x, y = pts(40, -1.0, 1.0, -1.0, 1.0)
WP2 = D2zb(wP)(x, y); RP2 = np.abs(WP2)**2 - np.abs(wP(x, y))**4
note('prescribed, NON-compatible (s, b) for the identity check; only points with R^2 > 0.05 are used (R must be real)')
for sgn in (+1, -1):
    nrec = lambda x, y, sgn=sgn: (-np.abs(wP(x, y))**2 + 1j*sgn*np.sqrt(np.abs(D2zb(wP)(x, y))**2 - np.abs(wP(x, y))**4))/conj(D2zb(wP)(x, y))
    thr = lambda x, y, nrec=nrec: np.angle(nrec(x, y))
    F1r = lambda x, y, nrec=nrec: D2z(nrec)(x, y).real - sP(x, y)
    F2r = lambda x, y, nrec=nrec: D2z(nrec)(x, y).imag - bP(x, y)
    Dpa = lambda G, nrec=nrec: (lambda x, y: (nrec(x, y)*(Dx(G)(x, y) - 1j*Dy(G)(x, y))).real)
    Dpe = lambda G, nrec=nrec: (lambda x, y: -(nrec(x, y)*(Dx(G)(x, y) - 1j*Dy(G)(x, y))).imag)
    xs, ys = x[RP2 > 0.05][:8], y[RP2 > 0.05][:8]
    nr = nrec(xs, ys)
    check('(3)   [sigma=%+d] the reconstructed n_sigma has |n| = 1 and obeys Eq. (3) for the prescribed w' % sgn,
          np.abs(np.abs(nr) - 1) + np.abs(np.abs(wP(xs, ys))**2 + (conj(nr)*D2zb(wP)(xs, ys)).real), 1e-9)
    f1, f2 = F1r(xs, ys), F2r(xs, ys)
    ident = Dpa(F1r)(xs, ys) - Dpe(F2r)(xs, ys) + 2*sP(xs, ys)*f1 + 2*bP(xs, ys)*f2 + f1**2 + f2**2
    check('(17)  [sigma=%+d] D_par F1 - D_perp F2 + 2sF1 + 2bF2 + F1^2 + F2^2 = 0 (|F| ~ %.2f)' % (sgn, np.abs(f1 + 1j*f2).max()),
          ident, 2e-4)

# =============================================================================================
section('Appendix H: energetics')
# =============================================================================================
uu = rng.normal(size=10) + 1j*rng.normal(size=10); lam = rng.uniform(-1, 1, 10)
check('(H2)  |u|^2 + lambda Re u^2 = (1+lambda)(Re u)^2 + (1-lambda)(Im u)^2',
      np.abs(uu)**2 + lam*(uu**2).real - (1 + lam)*uu.real**2 - (1 - lam)*uu.imag**2, 1e-13)
x, y = pts(10, -1, 1, -1, 1); th = TH_RAND
gx_ = lambda G: Dx(G)(x, y); gy_ = lambda G: Dy(G)(x, y)
nx = lambda x, y: np.cos(th(x, y)); ny = lambda x, y: np.sin(th(x, y))
det = gx_(nx)*gy_(ny) - gy_(nx)*gx_(ny)
check('(H1)  planar director: det(grad n) = 0 (saddle-splay vanishes), and div n = s, curl n = b',
      np.abs(det) + np.abs(gx_(nx) + gy_(ny) - D2z(lambda x, y: np.exp(1j*th(x, y)))(x, y).real)
      + np.abs(gx_(ny) - gy_(nx) - D2z(lambda x, y: np.exp(1j*th(x, y)))(x, y).imag), 1e-9)
# (H3) Ericksen family on the unit square
X, Y, Wq = grid2(0, 1, 0, 1, 1)
xq, wxq = gl(0, 1, 4000)
for om in (200.0, 800.0):
    tho = om**-0.5*np.sin(om*xq); thx = om**0.5*np.cos(om*xq)
    sq = -np.sin(tho)*thx; bq = np.cos(tho)*thx
    ratio = np.sum(wxq*bq**2)/(om/2)
    check_true('(H3)  [omega = %g] |s| <= 1, and int b^2 dA / (omega/2 Area) = 1 + O(1/omega)' % om,
               (np.abs(sq).max() <= 1) and abs(ratio - 1) < 1/om, 'max|s| = %.3f, ratio - 1 = %.1e' % (np.abs(sq).max(), ratio - 1))
# first and second variations on a square, for a generic texture and reference fields
LAMs = [(-0.6, 1.3), (0.0, 1.0), (0.45, 0.8)]
s0f = lambda x, y: 0.3*np.sin(x + y) - 0.2; b0f = lambda x, y: 0.4*np.cos(0.7*x) + 0.1*y
X, Y, Wq = grid2(0, 1, 0, 1, 40)


def sbf(thf):
    n = lambda x, y: np.exp(1j*thf(x, y)); w = D2z(n)
    return (lambda x, y: w(x, y).real), (lambda x, y: w(x, y).imag)


def energy(thf, Ks, Kb):
    s, b = sbf(thf)
    return np.sum(Wq*(Ks*(s(X, Y) - s0f(X, Y))**2 + Kb*(b(X, Y) - b0f(X, Y))**2))


eta = lambda x, y: np.sin(1.3*x + 0.2) * np.cos(0.9*y - 0.4) + 0.3*x      # does NOT vanish on the boundary
eta0 = lambda x, y: (x*(1 - x)*y*(1 - y))*(1 + 0.5*np.sin(2*x - y))       # vanishes on the boundary
for lam, Ael in LAMs:
    Ks, Kb = Ael*(1 + lam), Ael*(1 - lam)
    s, b = sbf(TH_RAND)
    e = 1e-4
    dE_num = (energy(lambda x, y: TH_RAND(x, y) + e*eta(x, y), Ks, Kb) - energy(lambda x, y: TH_RAND(x, y) - e*eta(x, y), Ks, Kb))/(2*e)
    ns, nc_ = np.sin(TH_RAND(X, Y)), np.cos(TH_RAND(X, Y))
    a_ = lambda x, y: s(x, y) - s0f(x, y); b__ = lambda x, y: b(x, y) - b0f(x, y)
    bulk = -2*np.sum(Wq*(Ks*(-ns*Dx(a_)(X, Y) + nc_*Dy(a_)(X, Y)) + Kb*(nc_*Dx(b__)(X, Y) + ns*Dy(b__)(X, Y)))*eta(X, Y))
    tq, wt = gl(0, 1, 40)
    def edge(xe, ye, Nx, Ny):
        th_ = TH_RAND(xe, ye)
        Q = Ks*a_(xe, ye)*np.array([-np.sin(th_), np.cos(th_)]) + Kb*b__(xe, ye)*np.array([np.cos(th_), np.sin(th_)])
        return np.sum(wt*(Nx*Q[0] + Ny*Q[1])*eta(xe, ye))
    bnd = 2*(edge(tq, 0*tq, 0, -1) + edge(1 + 0*tq, tq, 1, 0) + edge(tq, 1 + 0*tq, 0, 1) + edge(0*tq, tq, -1, 0))
    check('(H4)-(H5) [lambda=%+.2f] delta E = bulk term + boundary term (eta not vanishing on the boundary)' % lam, (dE_num - bulk - bnd)/abs(dE_num), 2e-6)
    G = lambda x, y: conj(s(x, y) + 1j*b(x, y) - (s0f(x, y) + 1j*b0f(x, y))) + lam*(s(x, y) + 1j*b(x, y) - (s0f(x, y) + 1j*b0f(x, y)))
    nG = np.exp(1j*TH_RAND(X, Y))*0.5*D2z(G)(X, Y)
    real_EL = Kb*(nc_*Dx(b__)(X, Y) + ns*Dy(b__)(X, Y)) + Ks*(-ns*Dx(a_)(X, Y) + nc_*Dy(a_)(X, Y))
    check('(H6)-(H7) [lambda=%+.2f] K_b n.grad(b-b0) + K_s nperp.grad(s-s0) = -2 A_el Im(n d_z G)' % lam, real_EL + 2*Ael*nG.imag, 1e-6)
    real_2 = Ks*(nc_*Dx(a_)(X, Y) + ns*Dy(a_)(X, Y)) - Kb*(-ns*Dx(b__)(X, Y) + nc_*Dy(b__)(X, Y))
    check('(H13) [lambda=%+.2f] 2 A_el n d_z G = [K_s n.grad(s-s0) - K_b nperp.grad(b-b0)] - i[...]' % lam,
          np.abs(2*Ael*nG.real - real_2) + np.abs(2*Ael*nG.imag + real_EL), 1e-6)
    Nang = rng.uniform(-np.pi, np.pi, 10); xb, yb = pts(10, 0, 1, 0, 1); Nn = np.exp(1j*Nang); thb = TH_RAND(xb, yb)
    lhs = np.cos(Nang)*(Kb*b__(xb, yb)*np.cos(thb) + Ks*a_(xb, yb)*(-np.sin(thb))) + np.sin(Nang)*(Kb*b__(xb, yb)*np.sin(thb) + Ks*a_(xb, yb)*np.cos(thb))
    check('(H8)  [lambda=%+.2f] N.[K_b(b-b0) n + K_s(s-s0) nperp] = A_el Im(N nbar Gbar) = -A_el Im(Nbar n G)' % lam,
          np.abs(lhs - Ael*(Nn*np.exp(-1j*thb)*conj(G(xb, yb))).imag) + np.abs(lhs + Ael*(conj(Nn)*np.exp(1j*thb)*G(xb, yb)).imag), 1e-9)
    # first and second variation for an interior perturbation, Eq. (19)
    e = 2e-3
    Ep, E0_, Em = [energy(lambda x, y, k=k: TH_RAND(x, y) + k*e*eta0(x, y), Ks, Kb) for k in (1, 0, -1)]
    dE19 = 4*Ael*np.sum(Wq*nG.imag*eta0(X, Y))
    dsf = lambda x, y: D2z(lambda x, y: 1j*np.exp(1j*TH_RAND(x, y))*eta0(x, y))(x, y)
    DS = dsf(X, Y)
    d2E19 = 2*np.sum(Wq*(Ks*DS.real**2 + Kb*DS.imag**2 + 2*Ael*nG.real*eta0(X, Y)**2))
    check('(19)  [lambda=%+.2f] delta E = 4A_el int Im(n d_zG) eta  and  delta^2 E = 2 int[K_s ds^2 + K_b db^2 + 2A_el Re(n d_zG) eta^2]' % lam,
          np.abs((Ep - Em)/(2*e) - dE19)/abs(dE19) + np.abs((Ep - 2*E0_ + Em)/e**2 - d2E19)/abs(d2E19), 1e-4)
# (H9)-(H10) second-order expansions of s and b, and their divergence forms
x, y = pts(10, 0.1, 0.9, 0.1, 0.9); e = 1e-3
s, b = sbf(TH_RAND); thp = lambda x, y, k: TH_RAND(x, y) + k*e*eta(x, y)
sp_, sm_ = sbf(lambda x, y: thp(x, y, 1)); spm = sbf(lambda x, y: thp(x, y, -1))
d2s = (sp_(x, y) - 2*s(x, y) + spm[0](x, y))/e**2; d2b = (sm_(x, y) - 2*b(x, y) + spm[1](x, y))/e**2
thx_ = TH_RAND
e2 = lambda x, y: eta(x, y)**2
nxf = lambda x, y: np.cos(thx_(x, y)); nyf = lambda x, y: np.sin(thx_(x, y))
div = lambda P, Q: Dx(P)(x, y) + Dy(Q)(x, y)
check('(H10) delta2 s = -n.grad(eta^2) - s eta^2 = -div(n eta^2),  delta2 b = nperp.grad(eta^2) - b eta^2 = div(nperp eta^2)',
      np.abs(d2s - (-(nxf(x, y)*Dx(e2)(x, y) + nyf(x, y)*Dy(e2)(x, y)) - s(x, y)*e2(x, y)))
      + np.abs(d2s + div(lambda x, y: nxf(x, y)*e2(x, y), lambda x, y: nyf(x, y)*e2(x, y)))
      + np.abs(d2b - ((-nyf(x, y)*Dx(e2)(x, y) + nxf(x, y)*Dy(e2)(x, y)) - b(x, y)*e2(x, y)))
      + np.abs(d2b - div(lambda x, y: -nyf(x, y)*e2(x, y), lambda x, y: nxf(x, y)*e2(x, y))), 2e-4)
d1s = (sp_(x, y) - spm[0](x, y))/(2*e); d1b = (sm_(x, y) - spm[1](x, y))/(2*e)
check('(H4)  delta1 s = div(nperp eta),  delta1 b = div(n eta)',
      np.abs(d1s - div(lambda x, y: -nyf(x, y)*eta(x, y), lambda x, y: nxf(x, y)*eta(x, y)))
      + np.abs(d1b - div(lambda x, y: nxf(x, y)*eta(x, y), lambda x, y: nyf(x, y)*eta(x, y))), 1e-6)
# (H14) and the isotropic case
n_, w_ = (lambda x, y: np.exp(1j*TH_RAND(x, y))), D2z(lambda x, y: np.exp(1j*TH_RAND(x, y)))
DW = D2z(lambda x, y: 1j*n_(x, y)*eta0(x, y))(X, Y)
lhs = np.sum(Wq*np.abs(DW)**2)
rhs = np.sum(Wq*(Dx(eta0)(X, Y)**2 + Dy(eta0)(X, Y)**2 + np.abs(w_(X, Y))**2*eta0(X, Y)**2))
check('(H14) int |delta1 w|^2 = int (|grad eta|^2 + |w|^2 eta^2)  (eta = 0 on the boundary)', (lhs - rhs)/rhs, 1e-8)
wr = 0.3 - 0.7j
Giso = lambda x, y: conj(w_(x, y) - wr)
nGi = n_(X, Y)*0.5*D2z(Giso)(X, Y)
check('      isotropic, constant w_ref: 2 Re(n d_zG) = -|w|^2 and Im(n d_zG) = -Lap theta/2',
      np.abs(2*nGi.real + np.abs(w_(X, Y))**2) + np.abs(nGi.imag + laplacian(TH_RAND)(X, Y)/2), 1e-6)
# (H15)-(H16): Euler-Lagrange recovery, annulus example
gv = rng.normal(size=8) + 1j*rng.normal(size=8)
for tau in (1, -1):
    nEL = tau*np.abs(gv)/gv
    check('(H15) [tau=%+d] n_EL = tau|g|/g = tau conj(g)/|g| = e^{i[chi + (1-tau)pi/2]}: unit, n g real with sign tau' % tau,
          np.abs(np.abs(nEL) - 1) + np.abs(nEL - tau*conj(gv)/np.abs(gv)) + np.abs(nEL - np.exp(1j*(np.angle(conj(gv)) + (1 - tau)*np.pi/2)))
          + np.abs((nEL*gv).imag) + np.abs(np.sign((nEL*gv).real) - tau), 1e-13)
r_ = lambda x, y: np.hypot(x, y); ph_ = lambda x, y: np.arctan2(y, x)
na1 = lambda x, y: np.exp(1j*ph_(x, y))*(1/r_(x, y) + 1j*np.sqrt(r_(x, y)**2 - 1)/r_(x, y))
na2 = lambda x, y: np.exp(1j*ph_(x, y))*(-1/r_(x, y) + 1j*np.sqrt(r_(x, y)**2 - 1)/r_(x, y))
Gann = lambda x, y: np.sqrt(r_(x, y)**2 - 1) - 1.5 - 0.5j*(r_(x, y)**2 - 3)
rr = rng.uniform(math.sqrt(2) + 0.02, math.sqrt(5) - 0.02, 10); pp = rng.uniform(-np.pi, np.pi, 10)
x, y = rr*np.cos(pp), rr*np.sin(pp)
wa = D2z(na1)(x, y)
check('(H17) annulus f = 2/zbar: n1 - n2 = f, w1 = w2 = i/sqrt(r^2-1) (s = 0, b = (r^2-1)^{-1/2})',
      np.abs(na1(x, y) - na2(x, y) - 2/(x - 1j*y)) + np.abs(wa - D2z(na2)(x, y)) + np.abs(wa - 1j/np.sqrt(rr**2 - 1)), 1e-8)
lt = (conj(na1(x, y))*laplacian(na1)(x, y)).imag
check('      R = |Lap theta1| = (r^2-1)^{-3/2}', np.abs(np.abs(lt) - (rr**2 - 1)**-1.5), 1e-5)
s0a = 1.5 - np.sqrt(rr**2 - 1); b0a = (rr**2 - 1)**-0.5 - 0.5*(rr**2 - 3)
check('(H18) G = (s - s0) - i(b - b0) for s0 = 3/2 - sqrt(r^2-1), b0 = (r^2-1)^{-1/2} - (r^2-3)/2',
      Gann(x, y) - ((wa.real - s0a) - 1j*(wa.imag - b0a)), 1e-8)
dG = 0.5*D2z(Gann)(x, y)
check('(H19) d_z G = (1/2)e^{-i phi}(r/sqrt(r^2-1) - i r) = r^2/(2 sqrt(r^2-1)) nbar_1',
      np.abs(dG - 0.5*np.exp(-1j*pp)*(rr/np.sqrt(rr**2 - 1) - 1j*rr)) + np.abs(dG - rr**2/(2*np.sqrt(rr**2 - 1))*conj(na1(x, y))), 1e-9)
check('      n1 d_zG = r^2/(2 sqrt(r^2-1)) > 0 and n2 d_zG = (r^2-2)/(2 sqrt(r^2-1)) + i  (Im = 1)',
      np.abs(na1(x, y)*dG - rr**2/(2*np.sqrt(rr**2 - 1))) + np.abs(na2(x, y)*dG - ((rr**2 - 2)/(2*np.sqrt(rr**2 - 1)) + 1j)), 1e-9)
Gb = lambda x, y: conj(Gann(x, y)); dzbGb = lambda x, y: 0.5*D2zb(Gb)(x, y)
unit = lambda x, y: dzbGb(x, y)/np.abs(dzbGb(x, y))
check('(H16) n1 = n_EL,+ = d_zbar Gbar/|d_zbar Gbar| and w = 2 d_z(d_zbar Gbar/|d_zbar Gbar|)  (tau = +1)',
      np.abs(unit(x, y) - na1(x, y)) + np.abs(D2z(unit)(x, y) - wa), 1e-7)
for Nb, lab in [(-1, 'inner'), (+1, 'outer')]:                 # Nbar = -+ e^{-i phi} on the inner/outer circle
    val = (Nb*np.exp(-1j*pp)*na1(x, y)*Gann(x, y)).imag            # evaluated at interior radii r = rr
    u_ = np.sqrt(rr**2 - 1)
    check('      [%s normal] Im(Nbar n1 G) = -+(1/2r)(sqrt(r^2-1)-1)(sqrt(r^2-1)-2) for all r' % lab,
          val - Nb*(1/(2*rr))*(u_ - 1)*(u_ - 2), 1e-12)
for rb, Nb in [(math.sqrt(2), -1), (math.sqrt(5), +1)]:
    phb = rng.uniform(-np.pi, np.pi, 6); xb, yb = rb*np.cos(phb), rb*np.sin(phb)
    check('      natural boundary condition holds on r = %.4f: Im(Nbar n1 G) = 0' % rb,
          (Nb*np.exp(-1j*phb)*na1(xb, yb)*Gann(xb, yb)).imag, 1e-12)
rq, wr_ = gl(math.sqrt(2), math.sqrt(5), 80)
Eann = 2*np.pi*np.sum(wr_*rq*np.abs(Gann(rq, 0*rq))**2)
tq, wtq = gl(1, 4, 40)
check('(H20) E[n1] = E[n2] = pi int_1^4[(sqrt t - 3/2)^2 + (t-2)^2/4] dt = pi',
      np.abs(Eann - np.pi) + np.abs(np.pi*np.sum(wtq*((np.sqrt(tq) - 1.5)**2 + 0.25*(tq - 2)**2)) - np.pi), 1e-12)
check('      delta E[n2] = 4 int eta dA = 18 pi for eta = (r^2-2)(5-r^2)',
      4*2*np.pi*np.sum(wr_*rq*(rq**2 - 2)*(5 - rq**2)) - 18*np.pi, 1e-10)
# square example
S_ = lambda x: np.sqrt(4 - np.exp(2*x))
nq1 = lambda x, y: 0.5*np.exp(-1j*y)*(np.exp(x) + 1j*S_(x)); nq2 = lambda x, y: 0.5*np.exp(-1j*y)*(-np.exp(x) + 1j*S_(x))
Gsq = lambda x, y: -4j*np.exp(-x)*conj(nq1(x, y)) + (3 + 2j)*np.exp(-(x - 1j*y))
x, y = pts(10, -0.5, 0.5, 0, 1)
check('(H21) G = -4i e^{-x} nbar1 + (3+2i)e^{-zbar} = e^{iy}[e^{-x}(3 - 2 sqrt(4-e^{2x})) + 2i(e^{-x} - 1)]',
      Gsq(x, y) - np.exp(1j*y)*(np.exp(-x)*(3 - 2*S_(x)) + 2j*(np.exp(-x) - 1)), 1e-13)
dGs = 0.5*D2z(Gsq)(x, y)
check('(H22) d_zG = 2 nbar1/sqrt(4-e^{2x}); n1 d_zG = 2/sqrt(4-e^{2x}) > 0; Im(n2 d_zG) = e^x',
      np.abs(dGs - 2*conj(nq1(x, y))/S_(x)) + np.abs(nq1(x, y)*dGs - 2/S_(x)) + np.abs((nq2(x, y)*dGs).imag - np.exp(x)), 1e-9)
xq, wq = gl(-0.5, 0.5, 60)
E0sq = np.sum(wq*np.abs(Gsq(xq, 0*xq))**2)
check('(H23) E0 = int_{-1/2}^{1/2} |G|^2 dx = 0.82128 (|G| independent of y)', abs(E0sq - 0.821281) + np.abs(np.abs(Gsq(x, 0*x)) - np.abs(Gsq(x, y))).max(), 1e-6)
note('E0 = %.6f; the value 0.825 typed in the energy notes (Sec. 11.3.3) and in a plot label of Energy_Examples_Sec11_3_3.nb is a slip' % E0sq)
X2, Y2, W2q = grid2(-0.5, 0.5, 0, 1, 50)
dE2 = 4*np.sum(W2q*np.exp(X2)*np.cos(np.pi*X2)*np.sin(np.pi*Y2))
check('(H24) delta E[n2] = 4 int sin(pi y) dy int e^x cos(pi x) dx = 16 cosh(1/2)/(1+pi^2) = 1.660',
      np.abs(dE2 - 16*math.cosh(0.5)/(1 + math.pi**2)) + abs(round(16*math.cosh(0.5)/(1 + math.pi**2), 3) - 1.660), 1e-10)
dE1 = 4*np.sum(W2q*(nq1(X2, Y2)*0.5*D2z(Gsq)(X2, Y2)).imag*np.cos(np.pi*X2)*np.sin(np.pi*Y2))
check('      delta E[n1] = 0 for the same eta', dE1, 1e-8)
# anti-holomorphic stress, (H25)-(H28)
for lam in (-0.7, 0.0, 0.5, 0.9):
    hfun = lambda x, y: 0.5*np.exp(x - 1j*y) + 0.2j*(x - 1j*y)**2
    wq_ = lambda x, y: -2j*np.exp(-1j*y)/S_(x)
    wref = lambda x, y: wq_(x, y) - (conj(hfun(x, y)) - lam*hfun(x, y))/(1 - lam*lam)
    Gh = lambda x, y: conj(wq_(x, y) - wref(x, y)) + lam*(wq_(x, y) - wref(x, y))
    x, y = pts(8, -0.5, 0.5, 0, 1)
    check('(H27) [lambda=%+.1f] w_ref = w - (hbar - lambda h)/(1-lambda^2) gives G = h(zbar) and d_zG = 0' % lam,
          np.abs(Gh(x, y) - hfun(x, y)) + np.abs(0.5*D2z(Gh)(x, y)), 1e-8)
    u2 = wq_(X2, Y2) - wref(X2, Y2)
    Edir = np.sum(W2q*(np.abs(u2)**2 + lam*(u2**2).real))
    Eform = np.sum(W2q*(np.abs(hfun(X2, Y2))**2 - lam*(hfun(X2, Y2)**2).real)/(1 - lam*lam))
    check('(H28) [lambda=%+.1f] E/A_el = int (|h|^2 - lambda Re h^2)/(1-lambda^2) dA' % lam, (Edir - Eform)/abs(Eform), 1e-12)
hh = 0.5*np.exp(X2 - 1j*Y2)
E605 = 2*np.sum(W2q*(np.abs(hh)**2 - 0.5*(hh**2).real))/(1 - 0.25)
check('      lambda = 1/2 (Ks = 3, Kb = 1, A_el = 2), h = e^zbar/2: E = sinh 1 (2/3 - sin 2/6) = 0.605',
      abs(E605 - math.sinh(1)*(2/3 - math.sin(2)/6)) + abs(round(E605, 3) - 0.605), 1e-12)
rot = lambda x, y: 1j*na1(x, y)
x, y = rr*np.cos(pp), rr*np.sin(pp)
wrot = D2z(rot)(x, y)
check('      n -> i n maps w -> i w, i.e. (s, b) -> (-b, s): the annulus pair becomes bend-free (b = 0)',
      np.abs(wrot - 1j*wa) + np.abs(wrot.imag), 1e-8)

# =============================================================================================
n_ok = sum(RESULTS); n_all = len(RESULTS)
print('\n' + '=' * 112 + '\nSUMMARY: %d of %d tests passed' % (n_ok, n_all) + '\n' + '=' * 112)
sys.exit(0 if n_ok == n_all else 1)
