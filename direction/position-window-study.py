#!/usr/bin/env python
# coding: utf-8

# Cluster position from position windows of different sizes, emulated with
# the cluster cells (EMBCaloClusterCells), centred where the sliding-window
# clustering centred its position window (offsets dT, dP from the cache of
# s-shape-cells.py), and with the 5x11 window re-centred in theta only or
# in theta and phi. For each energy:
#  - theta: Gaussian core sigma and 16-84% half width after a per-energy
#    S-curve correction (bin means in nu from half of the events, applied to
#    the other half), in units of the cell width;
#  - phi: median and 16-84% half width of phi_cl - phi_true, no correction,
#    in mrad.
# The saved cells are those of the final 9x17 window centred on the stored
# position: wide and off-centre windows can extend beyond them, in which case
# they are truncated (the emulation is then approximate).

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

from scurve_common import (cellWidth, position_in_cell, input_files, theta_of,
                           tower_theta, tower_phi, nPhiTower, read_cluster_cells,
                           barycentre, window_mask, samples_dir, setting)

#-----------------
# overall settings
#-----------------
# folder containing the samples paper_<config>/ (default: fullsim/run, for ALLEGRO in
# fullsim/ALLEGRO and the script run from direction/); option --samples-dir
samplesDir = samples_dir('../../run')
config = setting('config', 'LArPb')
sample = setting('sample', 'evaluation')
# variant of the samples (suffix of the sample directories, e.g. 'recentered_theta'; see input_files); the
# same as for s-shape-cells.py, whose cache is read
sampleTag = setting('sampleTag', '')
cacheDir = f'results/cells_{config}_{sample}' + (('_' + sampleTag) if sampleTag else '') + '/'
windows = [(5, 11), (7, 11), (9, 11), (5, 15), (5, 17), (7, 15), (7, 17), (9, 17)]
reference = (5, 11)
maxRecentringIterations = 3
matchTolerance = 0.5   # mm, window matching of s-shape-cells.py
plotDir = f'plots/{config}/position_windows' + (('_' + sampleTag) if sampleTag else '') + '/'
randomSeed = 42


def gaussian(x, norm, mu, sigma):
    return norm*np.exp(-0.5*((x - mu)/sigma)**2)

def core_sigma(values):
    mu = np.median(values)
    sigma = 0.5*np.diff(np.percentile(values, [16, 84]))[0]
    for _ in range(3):
        counts, edges = np.histogram(values, bins=60, range=(mu - 2.5*sigma, mu + 2.5*sigma))
        x = 0.5*(edges[:-1] + edges[1:])
        popt, _ = curve_fit(gaussian, x, counts, p0=[counts.max(), mu, sigma],
                            sigma=np.sqrt(np.maximum(counts, 1)))
        mu, sigma = popt[1], abs(popt[2])
    return sigma

def half_width(v):
    return 0.5*np.diff(np.percentile(v, [16, 84]))[0]

def corrected_theta_residual(theta, theta_true, train):
    """Residual (cell widths) of the test events after a 1D S-curve
    correction derived on the train events."""
    res = (theta - theta_true)/cellWidth
    nu = position_in_cell(theta, 4)
    fit = train & (np.abs(res) < 1)
    edges = np.linspace(-0.5, 0.5, 51)
    idx = np.clip(np.digitize(nu[fit], edges) - 1, 0, 49)
    counts = np.bincount(idx, minlength=50)
    means = np.bincount(idx, weights=res[fit], minlength=50)/np.maximum(counts, 1)
    # empty bins (small samples) are skipped in the interpolation
    filled = counts > 0
    corr = np.interp(nu, 0.5*(edges[:-1] + edges[1:])[filled], means[filled], period=1.0)
    return (res - corr)[~train]

def recentred(cell_arrays, ct, cp, X, Y, Z, t_start, p_start, in_phi, window=reference):
    """Window re-centred on the barycentre tower (theta, or theta and phi)."""
    x, y, z = X.copy(), Y.copy(), Z.copy()
    t0, p0 = t_start.copy(), p_start.copy()
    for _ in range(maxRecentringIterations):
        xw, yw, zw = barycentre(cell_arrays, window_mask(ct, cp, t0, p0, *window))
        ok = np.isfinite(xw)
        x[ok], y[ok], z[ok] = xw[ok], yw[ok], zw[ok]
        t1 = tower_theta(theta_of(x, y, z))
        p1 = tower_phi(np.arctan2(y, x)) if in_phi else p0
        if np.all(t1 == t0) and np.all(p1 == p0):
            break
        t0, p0 = t1, p1
    return theta_of(x, y, z), np.arctan2(y, x)


os.makedirs(plotDir, exist_ok=True)
names = [f'{t}x{p}' for t, p in windows] + ['5x11 re-centred theta', '5x11 re-centred theta+phi',
                                            '5x15 re-centred theta', '5x17 re-centred theta']
results = {n: {k: [] for k in ['theta_sigma', 'theta_q68', 'phi_bias', 'phi_q68']} for n in names}
energies = []
rng = np.random.default_rng(randomSeed)
for filename in input_files(config, sample, sampleTag, samplesDir=samplesDir):
    energy = int(filename.split('energy_')[1].split('_')[0])/1000.
    energies.append(energy)
    (theta_true, phi_true), (X, Y, Z), cell_arrays = read_cluster_cells(filename, with_phi=True)
    ce, cx, cy, cz = cell_arrays
    cache = np.load(f'{cacheDir}/cells_energy_{energy:g}.npz')
    theta_cl = theta_of(X, Y, Z)
    assert np.allclose(cache['theta_cl'], theta_cl, atol=1e-7), 'cache not aligned'
    ct = tower_theta(theta_of(cx, cy, cz))
    cp = tower_phi(np.arctan2(cy, cx))
    t_cl = tower_theta(theta_cl)
    p_cl = tower_phi(np.arctan2(Y, X))
    # centre of the original position window (stored position tower if not matched)
    matched = cache['match'] < matchTolerance
    t_centre = t_cl + np.where(matched, cache['dT'], 0)
    p_centre = (p_cl + np.where(matched, cache['dP'], 0)) % nPhiTower
    train = rng.random(len(theta_cl)) < 0.5

    positions = {}
    for (nT, nP), name in zip(windows, names):
        xw, yw, zw = barycentre(cell_arrays, window_mask(ct, cp, t_centre, p_centre, nT, nP))
        positions[name] = (theta_of(xw, yw, zw), np.arctan2(yw, xw))
    positions['5x11 re-centred theta'] = recentred(cell_arrays, ct, cp, X, Y, Z, t_cl, p_centre, False)
    positions['5x11 re-centred theta+phi'] = recentred(cell_arrays, ct, cp, X, Y, Z, t_cl, p_cl, True)
    positions['5x15 re-centred theta'] = recentred(cell_arrays, ct, cp, X, Y, Z, t_cl, p_centre, False, (5, 15))
    positions['5x17 re-centred theta'] = recentred(cell_arrays, ct, cp, X, Y, Z, t_cl, p_centre, False, (5, 17))
    if energy == energies[0]:
        th, ph = positions['5x11']
        print(f'check: 5x11 at the original centre reproduces the stored theta in '
              f'{np.mean(np.abs(th - theta_cl) < 1e-6):.3f} of the clusters')

    for name, (theta, phi) in positions.items():
        good = np.isfinite(theta)
        res = corrected_theta_residual(theta[good], theta_true[good], train[good])
        dphi = 1e3*np.angle(np.exp(1j*(phi[good] - phi_true[good])))
        results[name]['theta_sigma'].append(core_sigma(res))
        results[name]['theta_q68'].append(half_width(res))
        results[name]['phi_bias'].append(float(np.median(dphi)))
        results[name]['phi_q68'].append(half_width(dphi))

energies = np.array(energies)
ref = results['5x11']
for quantity, title in [('theta_sigma', 'theta, core sigma after 1D S-curve correction [cell width]'),
                        ('theta_q68', 'theta, 16-84% half width after 1D S-curve correction [cell width]'),
                        ('phi_q68', 'phi, 16-84% half width, no correction [mrad]'),
                        ('phi_bias', 'phi, median bias, no correction [mrad]')]:
    print()
    print(f'{config}: {title}' + ('' if quantity == 'phi_bias' else '; in brackets the change w.r.t. 5x11'))
    print(f'{"window":>26s} ' + ' '.join(f'{e:>14g}' for e in energies))
    for name in names:
        values = results[name][quantity]
        if quantity == 'phi_bias':
            row = ' '.join(f'{v:+14.3f}' for v in values)
        else:
            row = ' '.join(f'{v:7.4f}({100*(v/r - 1):+4.0f}%)' for v, r in zip(values, ref[quantity]))
        print(f'{name:>26s} ' + row)

    fig, (ax, axr) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                  gridspec_kw={'height_ratios': [2, 1]})
    for name in names:
        values = np.array(results[name][quantity])
        style = '--' if 're-centred' in name else '-'
        ax.plot(energies, values, 'o' + style, ms=4, label=name)
        if quantity != 'phi_bias':
            axr.plot(energies, values/np.array(ref[quantity]), 'o' + style, ms=4)
    ax.set_xscale('log')
    if quantity != 'phi_bias':
        ax.set_yscale('log')
        axr.axhline(1, color='grey', lw=0.5)
        axr.set_ylabel('ratio to 5x11')
    else:
        ax.axhline(0, color='grey', lw=0.5)
    ax.set_ylabel(title, fontsize=8)
    ax.set_title(f'{config}: position window (theta x phi towers)')
    ax.legend(fontsize=7, ncol=2)
    axr.set_xlabel('E [GeV]')
    fig.tight_layout()
    fig.savefig(f'{plotDir}/{quantity}.pdf')
    plt.close(fig)
print()
print('Plots saved in', plotDir)
