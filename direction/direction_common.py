# coding: utf-8

# Common tools for the regression of the photon direction (direction-*.py),
# on the datasets written by direction-data.py.
#
# Local frame: rotation around z by the azimuth of the leading cluster,
# phi_cl, so that X is the radial direction at the cluster, Y the transverse
# one (towards +phi) and Z = z. The photon line is described by four
# parameters at the plane X = rRef (about the depth of the shower):
#   Y_ref, Z_ref  crossing point [mm];
#   tY = u_Y/u_X, tZ = u_Z/u_X  slopes, i.e. tan(alpha) and tan(lambda)
#   w.r.t. the radial direction at the cluster.
# A photon from the origin pointing at the cluster has Y_ref = 0,
# Z_ref = rRef*z_cl/rho_cl, tY = 0, tZ = z_cl/rho_cl ("projective" line).
# Targets are given w.r.t. the projective line of the cluster:
#   dY = Y_ref, dZ = Z_ref - rRef*z_cl/rho_cl, tY, dtZ = tZ - z_cl/rho_cl.

import numpy as np
import torch.nn as nn

from scurve_common import position_in_cell, nLayers, mergedCellsTheta

rRef = 2300.            # mm, reference plane of the line parameters
fitLayers = range(1, nLayers)   # layers used in the line fit (not the presampler)
minLayerFraction = 0.01  # minimum energy fraction of a layer in the line fit
phiCellWidth = 2*np.pi/768
targetNames = ['dY', 'dZ', 'tY', 'dtZ']
targetUnits = ['mm', 'mm', 'mrad', 'mrad']   # for the residuals (slopes as angles)


def load(filename):
    """The dataset as a dict of arrays (memory-mapped is not possible with
    npz, so everything is read)."""
    with np.load(filename) as f:
        return {k: f[k] for k in f.files}


def cluster_frame(d):
    """Azimuth, radius and cot(theta) of the leading cluster."""
    phi = np.arctan2(d['cluster_y'], d['cluster_x'])
    rho = np.hypot(d['cluster_x'], d['cluster_y'])
    return phi, rho, d['cluster_z']/rho


def targets(d):
    """Truth line parameters w.r.t. the projective line of the cluster, (N, 4)."""
    phi, rho, cot = cluster_frame(d)
    c, s = np.cos(phi), np.sin(phi)
    X0 = d['truth_x0']*c + d['truth_y0']*s
    Y0 = -d['truth_x0']*s + d['truth_y0']*c
    uX = d['truth_px']*c + d['truth_py']*s
    uY = -d['truth_px']*s + d['truth_py']*c
    uZ = d['truth_pz']
    t = (rRef - X0)/uX
    Yref = Y0 + t*uY
    Zref = d['truth_z0'] + t*uZ
    return np.stack([Yref, Zref - rRef*cot, uY/uX, uZ/uX - cot], axis=1)


def angle_residuals(pred, truth, cot):
    """Residuals truth - pred in the reporting units: mm for dY, dZ and mrad
    for the angles alpha = atan(tY) and lambda = atan(tZ), tZ = dtZ + cot."""
    res = np.empty_like(truth)
    res[:, 0:2] = truth[:, 0:2] - pred[:, 0:2]
    res[:, 2] = 1e3*(np.arctan(truth[:, 2]) - np.arctan(pred[:, 2]))
    res[:, 3] = 1e3*(np.arctan(truth[:, 3] + cot) - np.arctan(pred[:, 3] + cot))
    return res


def layer_features(d):
    """Per-layer linear barycentres and widths of the cells in the local frame.
    Returns a dict of (N, nLayers) arrays: f (energy fraction), X, Y, dZ
    (Z - X*cot, w.r.t. the projective line of the cluster), sY, sZ (rms), and
    the event energy in the cells, esum (N,)."""
    n = len(d['cluster_e'])
    off = d['offsets']
    ncell = np.diff(off)
    evt = np.repeat(np.arange(n), ncell)
    phi, rho, cot = cluster_frame(d)
    c, s = np.cos(phi)[evt], np.sin(phi)[evt]
    x, y, z, e = d['cell_x'], d['cell_y'], d['cell_z'], d['cell_e'].astype(np.float64)
    X = x*c + y*s
    Y = -x*s + y*c
    dZ = z - X*cot[evt]
    key = evt*nLayers + d['cell_layer']
    del c, s

    def wsum(v):
        return np.bincount(key, weights=v, minlength=n*nLayers).reshape(n, nLayers)
    E = wsum(e)
    esum = E.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = {'f': E/esum[:, None]}
        for name, v in [('X', X), ('Y', Y), ('dZ', dZ)]:
            out[name] = wsum(e*v)/E
        out['sY'] = np.sqrt(np.maximum(wsum(e*Y*Y)/E - out['Y']**2, 0))
        out['sZ'] = np.sqrt(np.maximum(wsum(e*dZ*dZ)/E - out['dZ']**2, 0))
    out['f'] = np.nan_to_num(out['f'])
    out['esum'] = esum
    return out


def line_fit(lf):
    """Weighted straight-line fit of the per-layer barycentres (layers in
    fitLayers with f > minLayerFraction, weights f), Y and dZ vs X, evaluated
    at X = rRef. Returns (N, 4) predictions of the targets; the projective
    line (zeros) if fewer than two layers are usable."""
    L = list(fitLayers)
    w = np.where(lf['f'][:, L] > minLayerFraction, lf['f'][:, L], 0.)
    X = np.nan_to_num(lf['X'][:, L]) - rRef
    out = np.zeros((len(w), 4))
    sw = w.sum(axis=1)
    ok = (w > 0).sum(axis=1) >= 2
    with np.errstate(invalid='ignore', divide='ignore'):
        mX = (w*X).sum(axis=1)/sw
        vX = (w*(X - mX[:, None])**2).sum(axis=1)/sw
        for i, name in [(0, 'Y'), (1, 'dZ')]:
            V = np.nan_to_num(lf[name][:, L])
            mV = (w*V).sum(axis=1)/sw
            slope = (w*(X - mX[:, None])*(V - mV[:, None])).sum(axis=1)/sw/vX
            out[ok, i] = (mV - slope*mX)[ok]
            out[ok, i + 2] = slope[ok]
    # dZ = Z - X*cot: the slope of dZ vs X is tZ - cot, i.e. the target dtZ
    return out


def global_features(d, lf):
    """Cluster-level inputs: log E, cot(theta), position in the theta cell and
    in the phi cell (sin, cos), energy in the presampler."""
    phi, rho, cot = cluster_frame(d)
    theta = np.arctan2(rho, d['cluster_z'])
    nuT = position_in_cell(theta, 4)
    nuP = np.mod((phi + np.pi)/phiCellWidth, 1.0) - 0.5
    return np.stack([np.log(d['cluster_e']), cot,
                     np.sin(2*np.pi*nuT), np.cos(2*np.pi*nuT),
                     np.sin(2*np.pi*nuP), np.cos(2*np.pi*nuP),
                     np.log(np.maximum(lf['esum'], 1e-3))], axis=1)


def layer_nu(d, lf):
    """Position in the theta cell of each layer (cells of that layer, strips
    4x finer) of the per-layer barycentre, as sin and cos of 2 pi nu, (N, 2*nLayers);
    0 for empty layers. Lets the MLP learn the per-layer S-curves."""
    phi, rho, cot = cluster_frame(d)
    X = np.nan_to_num(lf['X'])
    Z = np.nan_to_num(lf['dZ']) + X*cot[:, None]
    theta = np.arctan2(np.hypot(X, np.nan_to_num(lf['Y'])), Z)
    nu = np.stack([position_in_cell(theta[:, i], mergedCellsTheta[i]) for i in range(nLayers)], axis=1)
    empty = lf['f'] <= 0
    sin, cos = np.sin(2*np.pi*nu), np.cos(2*np.pi*nu)
    sin[empty] = 0.
    cos[empty] = 0.
    return np.concatenate([sin, cos], axis=1)


def make_inputs(d, lf, fit, layerNu=False):
    """MLP inputs: per-layer f, Y, dZ, sY, sZ (and the per-layer position in
    the theta cell if layerNu), the cluster features and the line fit (the
    last 11 columns are the global inputs of the transformer)."""
    perLayer = [np.nan_to_num(lf[k]) for k in ['f', 'Y', 'dZ', 'sY', 'sZ']]
    if layerNu:
        perLayer.append(layer_nu(d, lf))
    return np.concatenate(perLayer + [global_features(d, lf), fit], axis=1).astype(np.float32)


# Reflection z -> -z, a symmetry of the barrel (the theta grid is symmetric
# about 90 deg to 5e-6 rad): X, Y unchanged, cot, dZ, dtZ, nu_theta change sign.
targetReflectionSigns = np.array([1, -1, 1, -1], dtype=np.float32)


def reflection_signs(layerNu=False):
    """Signs of the inputs of make_inputs under z -> -z."""
    one, flip = np.ones(nLayers), -np.ones(nLayers)
    perLayer = [one, one, flip, one, one] + ([flip, one] if layerNu else [])
    # log E, cot, sin/cos nu theta, sin/cos nu phi, log esum
    glob = np.array([1, -1, -1, 1, 1, 1, 1])
    return np.concatenate(perLayer + [glob, targetReflectionSigns]).astype(np.float32)


def symmetric_standardisation(X, signs):
    """Mean and std of the set X + its reflection (mean 0 for the odd inputs),
    so that the reflection of standardised inputs is a sign flip."""
    mean = np.where(signs < 0, 0., X.mean(axis=0, dtype=np.float64))
    std = np.sqrt(np.maximum(np.mean(np.square(X, dtype=np.float64), axis=0) - mean**2, 0)) + 1e-6
    return mean.astype(np.float32), std.astype(np.float32)


def build_model(nin, nout, hidden, dropout=0.0):
    """SiLU MLP."""
    layers, width = [], nin
    for h in hidden:
        layers += [nn.Linear(width, h), nn.SiLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        width = h
    layers.append(nn.Linear(width, nout))
    return nn.Sequential(*layers)


def line_to_beam(p):
    """Closest approach to the beam axis of the lines with absolute parameters
    p = (Yref, Zref, tY, tZ) in the local frame (see absolute_line), (N, 4).
    Returns z0 [mm], d0 [mm] (signed, > 0 if the line passes the axis on the
    +Y side) and theta of the direction."""
    Yref, Zref, tY, tZ = p.T
    # point (rRef + t, Yref + tY t, Zref + tZ t): minimise X^2 + Y^2
    t = -(rRef + Yref*tY)/(1 + tY**2)
    z0 = Zref + tZ*t
    d0 = (Yref - rRef*tY)/np.sqrt(1 + tY**2)
    theta = np.arctan2(np.sqrt(1 + tY**2), tZ)
    return z0, d0, theta


def absolute_line(p, cot):
    """(dY, dZ, tY, dtZ) w.r.t. the projective line -> (Yref, Zref, tY, tZ)."""
    return np.stack([p[:, 0], p[:, 1] + rRef*cot, p[:, 2], p[:, 3] + cot], axis=1)


def q68(v):
    return 0.5*np.diff(np.percentile(v, [16, 84]))[0]


def energy_bins():
    return np.geomspace(0.5, 100., 9)


def summary_table(res, energy, label, file=None):
    """Median and 16-84% half width of the residuals per energy bin."""
    edges = energy_bins()
    lines = [f'{label}: median / q68 per energy bin [GeV]',
             f'{"E":>13s} ' + ' '.join(f'{n + " [" + u + "]":>22s}' for n, u in zip(targetNames, targetUnits))]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (energy >= lo) & (energy < hi)
        if m.sum() < 20:
            continue
        lines.append(f'{lo:5.1f}-{hi:6.1f} ' + ' '.join(
            f'{np.median(res[m, i]):+9.2f} / {q68(res[m, i]):9.2f}' for i in range(4)))
    text = '\n'.join(lines)
    print(text)
    if file is not None:
        file.write(text + '\n\n')
    return text
