"""
make_figures_appendix.py -- the two figures that appear only in the appendices of
paper/partner_directors_appendix.tex:

  fig_app_quadratic.pdf  (Fig. 7, Appendix D 4)  the partner pair of the quadratic generator
                         f = (5 + zbar)^2/100 on its disk |z + 5| < 10 sqrt 2, drawn with exactly the
                         same five-panel routine as Figs. 3 and 4 (s, b, n_1, n_2, integral curves);
  fig_app_1d.pdf         (Fig. 8, Appendix F)    the square-root family s(x) = (a - 2cx)^(-1/2) for
                         a = 1, c = 4, which solves F_1 = 0 but not F_2 = 0, and its recovered director
                         n(x) = [-(a - 2cx)^(1/2) + i sigma (c^2 - a + 2cx)^(1/2)]/c with sigma = +1.

The five-panel drawing routine is not duplicated here: the block of make_figures.py that defines it
(from the line 'GREY = ...' up to, but not including, the first call 'draw([row_lin, ...') is read
from that file and executed, so both scripts always draw with identical code.  Only the colour range
of s and b is changed (+-1 instead of +-2.5), because the curvature of this example is smaller.

Usage:   python make_figures_appendix.py [output_dir]      (default: ../figures)
"""
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Circle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'figures')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'pdf.fonttype': 42,
})
BLUE = '#1f4e9c'


def save(fig, name, png_dpi=200):
    fig.savefig(os.path.join(OUT, name + '.pdf'), dpi=300)
    fig.savefig(os.path.join(OUT, name + '.png'), dpi=png_dpi)
    plt.close(fig)


# =========================================================================================
# Fig. 7 -- the quadratic generator f = (5 + zbar)^2/100   (Appendix D 4, Eq. (D5))
# =========================================================================================
src = open(os.path.join(HERE, 'make_figures.py')).read()
i0 = src.index('GREY = LinearSegmentedColormap')
i1 = src.index("draw([row_lin, row_exp, row_cos]")
block = src[i0:i1].replace("NORM_S, [-2, -1, 0, 1, 2], '', False)", "NORM_S, TICKS_S, '', False)")
assert block != src[i0:i1], 'make_figures.py changed: colour-bar line not found'
ns = {'__file__': os.path.join(HERE, 'make_figures.py'), '__name__': 'make_figures_block'}
exec(src[:src.index('# ---- common style')], ns)          # the imports and OUT of make_figures.py
ns.update(OUT=OUT, save=save, TICKS_S=[-2, -1, 0, 1, 2])
exec(src[src.index('BLUE, RED ='):src.index('def save(')], ns)   # colours
exec(block, ns)                                                  # GREY, NORM_*, rows, ctitle, frame, quiv, marks, colorbar, draw

C0, RC = -5.0, 10*math.sqrt(2)          # double zero of f, and radius of the domain |f| < 2


def marks_quadratic(ax, r):
    """the double zero z = -5 and the circle |z + 5| = 10 sqrt 2 where |f| = 2"""
    ax.plot([C0], [0], 'o', ms=2.6, mfc='k', mec='white', mew=0.4, zorder=5)
    ax.add_patch(Circle((C0, 0), RC, fill=False, lw=0.6, color='k', zorder=4))


ns['marks'] = marks_quadratic
ns['NORM_S'] = Normalize(-1.0, 1.0); ns['VS'] = 1.0; ns['TICKS_S'] = [-1, -0.5, 0, 0.5, 1]

L = RC + 0.4
xl, yl = (C0 - L, C0 + L), (-L, L)
X, Y = np.meshgrid(np.linspace(*xl, 420), np.linspace(*yl, 420)); Z = X + 1j*Y
inside = np.abs(Z + 5) < RC
with np.errstate(invalid='ignore', divide='ignore'):
    Fq = (5 + np.conj(Z))**2/100; Aq = np.abs(Fq)
    Wq = -1j*Fq**2*(5 + Z)/(25*Aq**3*np.sqrt(4 - Aq**2))          # Eq. (D5)
fq = lambda u: (5 + u)**2/100
row_q = dict(name=r'$f=(5+\bar z)^2/100$', xl=xl, yl=yl, X=X, Y=Y,
             s=np.where(inside, Wq.real, np.nan), b=np.where(inside, Wq.imag, np.nan), chord=np.where(inside, Aq, np.nan),
             fgrid=lambda GX, GY: (5 + GX - 1j*GY)**2/100, fA=ns['partner_field'](fq, +1), fB=ns['partner_field'](fq, -1),
             nq=(8, 8), xt=([-15, -5, 5], None), yt=[-10, 0, 10], seed=(C0 + 3.1, 1.4), zeros=None, circle=None,
             labs=[r'$s_1=s_2$', r'$b_1=b_2$'], nopartner=False)
ns['draw']([row_q], 'fig_app_quadratic', side_bars=True)

# =========================================================================================
# Fig. 8 -- the square-root family of Appendix F (a = 1, c = 4)
# =========================================================================================
a, c = 1.0, 4.0
xl, xr = a/(2*c) - c/2, a/(2*c)          # the interval -15/8 < x < 1/8, Eq. (F6)
fig = plt.figure(figsize=(3.4, 1.42))
ax = fig.add_axes([0.105, 0.25, 0.36, 0.63])
x = np.linspace(xl, xr - 0.012, 600)
ax.plot(x, 1/np.sqrt(a - 2*c*x), color=BLUE, lw=1.2)                       # Eq. (F5)
for xv in (xl, xr):
    ax.axvline(xv, color='0.45', ls='--', lw=0.7)
ax.set_xlim(-2.0, 0.25); ax.set_ylim(0, 2.6)
ax.set_xticks([-2, -1, 0]); ax.set_yticks([0, 1, 2])
ax.set_xlabel('$x$', labelpad=1); ax.set_ylabel('$s(x)$', labelpad=1)
ax.text(-0.03, 1.04, "(a)", transform=ax.transAxes, fontsize=8)
ax.text(-1.0, 1.85, r'$s=(1-8x)^{-1/2}$', fontsize=7.5, ha='center')

ax = fig.add_axes([0.56, 0.25, 0.42, 0.63])
gx = np.linspace(-1.75, 0.0, 8); gy = np.array([-0.6, -0.3, 0.0, 0.3, 0.6])
GX, GY = np.meshgrid(gx, gy)
NX = -np.sqrt(a - 2*c*GX)/c; NY = np.sqrt(c*c - a + 2*c*GX)/c                # Eq. (F8), sigma = +1
ax.quiver(GX, GY, NX, NY, color=BLUE, pivot='mid', angles='xy', scale_units='xy', scale=1/0.21,
          width=0.011, headwidth=3.2, headlength=3.6, headaxislength=3.2)
for xv in (xl, xr):
    ax.axvline(xv, color='0.45', ls='--', lw=0.7)
ax.set_xlim(-2.0, 0.25); ax.set_ylim(-0.85, 0.85); ax.set_aspect('equal')
ax.set_xticks([-2, -1, 0]); ax.set_yticks([-0.5, 0, 0.5])
ax.set_xlabel('$x$', labelpad=1); ax.set_ylabel('$y$', labelpad=0)
ax.text(-0.03, 1.04, "(b)", transform=ax.transAxes, fontsize=8)
save(fig, 'fig_app_1d', png_dpi=250)
print('appendix figures written to', os.path.abspath(OUT))
