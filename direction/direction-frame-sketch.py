# coding: utf-8

# Sketch (not to scale) of the local frame and of the line parameters used as
# targets by direction-mlp.py and direction-transformer.py (see
# direction_common.py): transverse view and X-Z view of the cluster frame.
# Output: plots/direction_frame.{pdf,png}

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Wedge, Rectangle

xRef = 10.          # plane X = rRef (2300 mm)
xFront = 9.45       # ECAL front face (2172.8 mm)
xBack = 11.8
xCl = 10.3          # cluster barycentre
cPhoton = '#2a78d6'
cProj = '#7a7974'
cEcal = '#eb6834'


def angle_arc(ax, centre, radius, a1, a2, label, labelRadius=None, **kw):
    """Arc between the angles a1 and a2 (degrees) with a label at the middle."""
    ax.add_patch(Arc(centre, 2*radius, 2*radius, theta1=a1, theta2=a2, lw=1.2, **kw))
    am = np.radians(0.5*(a1 + a2))
    r = labelRadius or 1.25*radius
    ax.text(centre[0] + r*np.cos(am), centre[1] + r*np.sin(am), label,
            ha='center', va='center', fontsize=13)


def bracket(ax, x, y1, y2, label, dx=-0.25):
    ax.annotate('', xy=(x + dx, y1), xytext=(x + dx, y2),
                arrowprops=dict(arrowstyle='<->', lw=1.0))
    ax.text(x + dx - 0.12, 0.5*(y1 + y2), label, ha='right', va='center', fontsize=12)


def axis_arrow(ax, start, end, label, **kw):
    ax.annotate('', xy=end, xytext=start,
                arrowprops=dict(arrowstyle='->', lw=1.3, **kw))
    ax.text(end[0], end[1], label, ha='left', va='bottom', fontsize=13)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))

# ---------------- transverse view, rotated by phi_cl ----------------
ax = ax1
ax.add_patch(Wedge((0, 0), xBack, -14, 14, width=xBack - xFront, color=cEcal, alpha=0.12))
ax.text(10.6, 2.75, 'ECAL', color=cEcal, fontsize=12, ha='center')
axis_arrow(ax, (0, 0), (12.3, 0), 'X (radial at the cluster)')
axis_arrow(ax, (0, 0), (0, 2.6), 'Y (towards +φ)')
phiCl = 20.
axis_arrow(ax, (0, 0), (4.5*np.cos(np.radians(-phiCl)), 4.5*np.sin(np.radians(-phiCl))),
           'x (global)', ls=':')
angle_arc(ax, (0, 0), 2.6, -phiCl, 0, r'$\varphi_{cl}$', labelRadius=3.2)
ax.plot([xRef, xRef], [-3.3, 2.4], 'k--', lw=1)
ax.text(xRef + 0.08, -3.45, r'plane $X = r_{ref}$ = 2300 mm', fontsize=11, ha='center', va='top')
ax.plot(xCl, 0, '*', ms=16, color=cEcal, zorder=5)
ax.text(xCl + 0.2, 0.25, 'cluster', fontsize=12)
ax.text(5.0, 0.15, 'projective line (Y = 0)', color=cProj, fontsize=11, ha='center')

# photon line: vertex V, slope tan(alpha), crossing the plane at Y_ref
alpha = 0.18
yRef = -0.8
u = np.array([np.cos(alpha), np.sin(alpha)])
V = np.array([2.0, yRef - (xRef - 2.0)*np.tan(alpha)])
end = V + (xBack + 0.3 - V[0])/u[0]*u
P = V - (V @ u)*u    # point of closest approach to the beam axis
ax.plot([V[0], end[0]], [V[1], end[1]], color=cPhoton, lw=2)
ax.plot([P[0], V[0]], [P[1], V[1]], color=cPhoton, lw=1.2, ls='--')
ax.plot(*V, 'o', color=cPhoton, ms=7)
ax.text(V[0] + 0.1, V[1] - 0.35, 'vertex', color=cPhoton, fontsize=12)
ax.text(6.3, -1.75, 'photon', color=cPhoton, fontsize=12)
ax.plot([0, P[0]], [0, P[1]], 'k:', lw=1.2)
ax.text(0.5*P[0] - 0.15, 0.5*P[1], r'$d_0$', fontsize=13, ha='right')
ax.plot(xRef, yRef, 'o', color=cPhoton, ms=6)
bracket(ax, xRef, 0, yRef, r'$Y_{ref}$ = dY')
ax.plot([xRef, xRef + 1.6], [yRef, yRef], 'k:', lw=0.8)
angle_arc(ax, (xRef, yRef), 1.4, 0, np.degrees(alpha), r'$\alpha$', labelRadius=1.75)
ax.text(0.2, -4.3, r'tY = tan $\alpha$  (= $u_Y/u_X$)', fontsize=12)
ax.set_title('transverse view, rotated by $\\varphi_{cl}$', fontsize=13)
ax.set_xlim(-1, 13.5)
ax.set_ylim(-4.6, 3.3)

# ---------------- X-Z view ----------------
ax = ax2
ax.add_patch(Rectangle((xFront, -2.8), xBack - xFront, 9.0, color=cEcal, alpha=0.12))
ax.text(10.6, 5.75, 'ECAL', color=cEcal, fontsize=12, ha='center')
axis_arrow(ax, (0, 0), (12.3, 0), 'X')
axis_arrow(ax, (0, -2.8), (0, 6.3), 'z (beam axis)')
zCl = 4.0
cot = zCl/xCl
ax.plot([0, xBack + 0.3], [0, cot*(xBack + 0.3)], color=cProj, lw=1.5)
ax.text(5.3, 2.55, 'projective line', color=cProj, fontsize=11, rotation=np.degrees(np.arctan(cot)),
        ha='center')
angle_arc(ax, (0, 0), 2.2, np.degrees(np.arctan(cot)), 90, r'$\theta_{cl}$', labelRadius=2.7)
ax.plot(xCl, zCl, '*', ms=16, color=cEcal, zorder=5)
ax.text(xCl - 0.4, zCl + 0.7, r'cluster ($\rho_{cl}$, $z_{cl}$)', fontsize=12)
ax.plot([xRef, xRef], [-2.8, 5.6], 'k--', lw=1)

tanLam = 0.55
zRef = 3.3
zProj = xRef*cot
X0, Z0 = 2.0, zRef + (2.0 - xRef)*tanLam
xe = xBack + 0.3
ax.plot([X0, xe], [Z0, zRef + (xe - xRef)*tanLam], color=cPhoton, lw=2)
ax.plot([0, X0], [zRef - xRef*tanLam, Z0], color=cPhoton, lw=1.2, ls='--')
ax.plot(X0, Z0, 'o', color=cPhoton, ms=7)
ax.text(X0 + 0.15, Z0 - 0.45, 'vertex', color=cPhoton, fontsize=12)
ax.plot(0, zRef - xRef*tanLam, 's', color='k', ms=6)
ax.text(-0.15, zRef - xRef*tanLam, r'$z_0$', fontsize=13, ha='right', va='center')
ax.plot(xRef, zRef, 'o', color=cPhoton, ms=6)
ax.plot(xRef, zProj, 'o', color=cProj, ms=6)
bracket(ax, xRef, zProj, zRef, 'dZ', dx=-0.25)
ax.annotate(r'$Z_{ref}$', xy=(xRef, zRef), xytext=(xRef + 0.5, zRef - 1.1), fontsize=12,
            arrowprops=dict(arrowstyle='-', lw=0.6))
ax.annotate(r'$r_{ref}\,z_{cl}/\rho_{cl}$', xy=(xRef, zProj), xytext=(5.2, 5.0), fontsize=12,
            arrowprops=dict(arrowstyle='-', lw=0.6))
ax.plot([xRef, xRef + 1.6], [zRef, zRef], 'k:', lw=0.8)
angle_arc(ax, (xRef, zRef), 1.3, 0, np.degrees(np.arctan(tanLam)), r'$\lambda$', labelRadius=1.65)
ax.text(0.6, -3.6, r'tZ = tan $\lambda$  (= $u_Z/u_X$),   dtZ = tan $\lambda$ $-$ $z_{cl}/\rho_{cl}$',
        fontsize=12)
ax.set_title('X–Z view (plane of the beam axis and of the cluster)', fontsize=13)
ax.set_xlim(-1.2, 13.5)
ax.set_ylim(-4.0, 6.8)

for ax in (ax1, ax2):
    ax.set_aspect('equal')
    ax.axis('off')
fig.text(0.5, 0.01, 'not to scale; targets (dY, dZ, tY, dtZ) = photon line minus projective line at '
         r'$X = r_{ref}$; the networks predict (target $-$ line fit)/scale', ha='center', fontsize=11)
fig.tight_layout(rect=(0, 0.04, 1, 1))
for ext in ('pdf', 'png'):
    fig.savefig(f'plots/direction_frame.{ext}', dpi=150)
