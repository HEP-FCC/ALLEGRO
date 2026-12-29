#!/usr/bin/env python
# coding: utf-8

# Cell-level study of the cluster theta S-curve.
#
# For the leading cluster of each event, from its cells (EMBCaloClusterCells,
# i.e. the final 9x17 theta x phi tower window of the sliding-window
# clustering):
#  - the linear energy-weighted (x, y, z) barycentre of ALL the cells
#  - the position window (posT x posP towers) whose barycentre reproduces the
#    stored cluster position, searched among the window centres around the
#    cluster; its centre offset dT (in theta towers) with respect to the
#    tower of the cluster position tells whether the window is centred on
#    the shower.
# The S-curves of the stored cluster position and of the all-cells
# barycentre are compared per energy, and the former is split by dT.
#
# Three position definitions are then compared after a per-energy S-curve
# correction (derived on half of the events, applied to the other half):
#  - 'cluster'   : stored cluster position (posT x posP window)
#  - 'recentred' : posT x posP window re-centred on the tower of the
#                  barycentre, iterated until the tower is stable
#  - 'recentred theta only': the same, re-centring only in theta and
#                  keeping the phi centre of the sliding window
#  - 'all cells' : all the cells of the cluster
#
# Towers (CaloTowerToolFCCee): idTheta = floor((pi - theta)/dTheta),
# idPhi = floor((phi + pi)/dPhi); with dTheta = cellWidth = pi/320 they are
# aligned with the theta cells.

import os
import numpy as np
import awkward as ak
import uproot
import matplotlib.pyplot as plt

from scipy.optimize import curve_fit

from scurve_common import (cellWidth, position_in_cell, input_files, cells,
                           dPhiTower, nPhiTower, theta_of, tower_theta, tower_phi,
                           read_cluster_cells, barycentre, window_mask, samples_dir, setting)

#-----------------
# overall settings
#-----------------
# folder containing the samples paper_<config>/ (default: fullsim/run, for ALLEGRO in
# fullsim/ALLEGRO and the script run from direction/); option --samples-dir
samplesDir = samples_dir('../../run')
config = setting('config', 'LArPb')
sample = setting('sample', 'evaluation')
# variant of the samples (suffix of the sample directories, e.g. 'recentered_theta'; see input_files)
sampleTag = setting('sampleTag', '')
maxEvents = setting('maxEvents', None)  # None: all events (per file)

clusters = 'AugmentedEMBCaloClusters'

# sliding-window clustering, StandardSize configuration in digi_reco.py
posT, posP = 5, 11                # position window, theta x phi towers
# window centres tried around the tower of the cluster position
searchT, searchP = 4, 8
# a window is accepted as the one used if its barycentre is this close to
# the stored cluster position [mm]
matchTolerance = 0.5

# Profiles: residuals beyond maxResidual (cell width units) excluded
nbins = 20
maxResidual = 1.0
# energies [GeV] for which the S-curve is split by window offset dT
splitEnergies = [0.3, 0.5, 1., 10.]

# maximum number of re-centring iterations of the position window
maxRecentringIterations = setting('maxRecentringIterations', 3)

# per-energy S-curve correction used to compare the position definitions:
# bin means in nu from a random half of the events, applied to the other
# half; Gaussian core fitted iteratively in mu +/- fitCoreNsigma*sigma
correctionBins = 50
fitCoreNsigma = 2.5
fitCoreIterations = 3
randomSeed = 42

plotDir = 'plots/' + config + '/cells_' + sample + (('_' + sampleTag) if sampleTag else '') + '/'
cacheDir = 'results/cells_' + config + '_' + sample + (('_' + sampleTag) if sampleTag else '') + '/'


# ============================================================
# Helper functions
# ============================================================

def analyse_file(filename):
    """
    Per event with a cluster: true theta, cluster theta, all-cells theta,
    theta of the matched position window, its offset (dT, dP) and the
    distance of its barycentre from the cluster position.
    """
    theta_true, (X, Y, Z), cell_arrays = read_cluster_cells(filename, maxEvents)
    ce, cx, cy, cz = cell_arrays
    xa, ya, za = barycentre(cell_arrays, ce == ce)

    # position window: try the centres around the tower of the cluster
    # position, keep the one whose barycentre is closest to it
    ct = tower_theta(theta_of(cx, cy, cz))
    cp = tower_phi(np.arctan2(cy, cx))
    t0 = tower_theta(theta_of(X, Y, Z))
    p0 = tower_phi(np.arctan2(Y, X))
    best = np.full(len(X), np.inf)
    best_theta = np.full(len(X), np.nan)
    best_dT = np.zeros(len(X), dtype=int)
    best_dP = np.zeros(len(X), dtype=int)
    for dT in range(-searchT, searchT + 1):
        for dP in range(-searchP, searchP + 1):
            xw, yw, zw = barycentre(cell_arrays, window_mask(ct, cp, t0 + dT, p0 + dP, posT, posP))
            dist = np.sqrt((xw - X)**2 + (yw - Y)**2 + (zw - Z)**2)
            better = np.nan_to_num(dist, nan=np.inf) < best
            best[better] = dist[better]
            best_theta[better] = theta_of(xw, yw, zw)[better]
            best_dT[better] = dT
            best_dP[better] = dP

    return {
        'theta_true': theta_true,
        'theta_cl': theta_of(X, Y, Z),
        'theta_all': theta_of(xa, ya, za),
        'theta_win': best_theta,
        'dT': best_dT,
        'dP': best_dP,
        'match': best,
    }

def recentre_file(filename, window_dP=None):
    """
    Position from the posT x posP window re-centred on the tower of the
    barycentre, starting from the stored cluster position and iterating
    until the tower no longer changes (at most maxRecentringIterations).
    With window_dP (phi offset of the original position window, from
    analyse_file) only theta is re-centred and the window keeps the phi
    centre of the original sliding window.
    Returns the re-centred theta and the number of iterations that moved
    the window.
    """
    _, (X, Y, Z), cell_arrays = read_cluster_cells(filename, maxEvents)
    ce, cx, cy, cz = cell_arrays
    ct = tower_theta(theta_of(cx, cy, cz))
    cp = tower_phi(np.arctan2(cy, cx))
    x, y, z = X.copy(), Y.copy(), Z.copy()
    t0 = tower_theta(theta_of(x, y, z))
    p0 = tower_phi(np.arctan2(y, x))
    if window_dP is not None:
        p0 = (p0 + window_dP) % nPhiTower
    nmoved = np.zeros(len(x), dtype=int)
    for iteration in range(maxRecentringIterations):
        xw, yw, zw = barycentre(cell_arrays, window_mask(ct, cp, t0, p0, posT, posP))
        valid = np.isfinite(xw)
        x[valid], y[valid], z[valid] = xw[valid], yw[valid], zw[valid]
        t1 = tower_theta(theta_of(x, y, z))
        p1 = tower_phi(np.arctan2(y, x)) if window_dP is None else p0
        moved = (t1 != t0) | (p1 != p0)
        nmoved += moved
        t0, p0 = t1, p1
        if not moved.any():
            break
    return {'theta_rec': theta_of(x, y, z), 'nmoved': nmoved}

def gaussian(x, norm, mu, sigma):
    return norm*np.exp(-0.5*((x - mu)/sigma)**2)

def core_sigma(values):
    """
    Gaussian core width, fitted iteratively in mu +/- fitCoreNsigma*sigma.
    Returns sigma and its error.
    """
    mu = np.median(values)
    sigma = 0.5*np.diff(np.percentile(values, [16, 84]))[0]
    err = np.nan
    for _ in range(fitCoreIterations):
        lo, hi = mu - fitCoreNsigma*sigma, mu + fitCoreNsigma*sigma
        counts, edges = np.histogram(values, bins=60, range=(lo, hi))
        x = 0.5*(edges[:-1] + edges[1:])
        popt, pcov = curve_fit(gaussian, x, counts, p0=[counts.max(), mu, sigma],
                               sigma=np.sqrt(np.maximum(counts, 1)))
        mu, sigma, err = popt[1], abs(popt[2]), np.sqrt(pcov[2, 2])
    return sigma, err

def corrected_core_sigma(theta, theta_true, train):
    """
    Correct the residual with the S-curve (bin means in nu, periodic linear
    interpolation) derived on the 'train' events, and fit the Gaussian core
    of the corrected residual of the other events.
    """
    res = (theta - theta_true)/cellWidth
    nu = position_in_cell(theta, 4)
    fit = train & (np.abs(res) < maxResidual)
    edges = np.linspace(-0.5, 0.5, correctionBins + 1)
    idx = np.clip(np.digitize(nu[fit], edges) - 1, 0, correctionBins - 1)
    counts = np.bincount(idx, minlength=correctionBins)
    means = np.bincount(idx, weights=res[fit], minlength=correctionBins)/np.maximum(counts, 1)
    centres = 0.5*(edges[:-1] + edges[1:])
    # empty bins (small samples) are skipped in the interpolation
    filled = counts > 0
    correction = np.interp(nu, centres[filled], means[filled], period=1.0)
    test = ~train
    return core_sigma(res[test] - correction[test])

def scurve(theta, theta_true, mask=None):
    """Bin centres, mean residual, its error, and the sin(2 pi nu) amplitude."""
    res = (theta - theta_true)/cellWidth
    nu = position_in_cell(theta, 4)
    sel = np.abs(res) < maxResidual
    if mask is not None:
        sel &= mask
    edges = np.linspace(-0.5, 0.5, nbins + 1)
    idx = np.clip(np.digitize(nu[sel], edges) - 1, 0, nbins - 1)
    n = np.bincount(idx, minlength=nbins)
    s1 = np.bincount(idx, weights=res[sel], minlength=nbins)
    s2 = np.bincount(idx, weights=res[sel]**2, minlength=nbins)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = s1/n
        err = np.sqrt((s2/n - mean**2)/n)
    s = np.sin(2*np.pi*nu[sel])
    amp = np.mean(res[sel]*s)/np.mean(s*s) if sel.sum() else np.nan
    return 0.5*(edges[:-1] + edges[1:]), mean, err, amp

def half_width(theta, theta_true):
    """16-84% half-width of the residual, in cell width units."""
    res = (theta - theta_true)/cellWidth
    return 0.5*np.diff(np.percentile(res, [16, 84]))[0]


#======================================================
# Run over the files (cached)
#======================================================

os.makedirs(plotDir, exist_ok=True)
os.makedirs(cacheDir, exist_ok=True)

results = {}
for filename in input_files(config, sample, sampleTag, samplesDir=samplesDir):
    energy = int(filename.split('energy_')[1].split('_')[0])/1000.
    cache = f'{cacheDir}/cells_energy_{energy:g}.npz'
    if os.path.exists(cache):
        print('Using cached results', cache)
        results[energy] = dict(np.load(cache))
    else:
        results[energy] = analyse_file(filename)
        np.savez(cache, **results[energy])
    cache = f'{cacheDir}/recentred_energy_{energy:g}.npz'
    if os.path.exists(cache):
        print('Using cached results', cache)
        results[energy].update(dict(np.load(cache)))
    else:
        recentred = recentre_file(filename)
        np.savez(cache, **recentred)
        results[energy].update(recentred)
    # re-centring in theta only, keeping the phi centre of the sliding window
    cache = f'{cacheDir}/recentred_theta_energy_{energy:g}.npz'
    if os.path.exists(cache):
        print('Using cached results', cache)
        recentred = dict(np.load(cache))
    else:
        recentred = recentre_file(filename, window_dP=results[energy]['dP'])
        np.savez(cache, **recentred)
    results[energy]['theta_rec_t'] = recentred['theta_rec']

print()
print(f'{"E [GeV]":>8s} {"N":>6s} {"matched":>7s} {"dT=0":>6s} {"dT<0":>6s} {"dT>0":>6s} '
      f'{"A(cluster)":>10s} {"A(all)":>8s} {"hw(cluster)":>11s} {"hw(all)":>8s}')
for energy, r in results.items():
    ok = r['match'] < matchTolerance
    _, _, _, a_cl = scurve(r['theta_cl'], r['theta_true'])
    _, _, _, a_all = scurve(r['theta_all'], r['theta_true'])
    print(f'{energy:8g} {len(ok):6d} {ok.mean():7.3f} '
          f'{np.mean(r["dT"][ok] == 0):6.3f} {np.mean(r["dT"][ok] < 0):6.3f} '
          f'{np.mean(r["dT"][ok] > 0):6.3f} {a_cl:+10.4f} {a_all:+8.4f} '
          f'{half_width(r["theta_cl"], r["theta_true"]):11.4f} '
          f'{half_width(r["theta_all"], r["theta_true"]):8.4f}')
print('A: sin(2 pi nu) amplitude of the S-curve (negative = towards the cell '
      'centre); hw: 16-84% half-width of the raw residual; both in cell width units')


#======================================================
# Comparison of the position definitions
#======================================================

definitions = [('cluster', 'theta_cl'), ('recentred', 'theta_rec'),
               ('recentred theta only', 'theta_rec_t'), ('all cells', 'theta_all')]
rng = np.random.default_rng(randomSeed)
comparison = {name: [] for name, _ in definitions}

print()
print('Position definitions: raw 16-84% half-width, S-curve amplitude, and')
print('Gaussian core sigma after a per-energy S-curve correction (cell widths)')
print(f'{"E [GeV]":>8s} {"changed":>7s} ' + ' '.join(
    f'{name + " hw/A/sigma":>30s}' for name, _ in definitions))
for energy, r in results.items():
    train = rng.random(len(r['theta_true'])) < 0.5
    changed = np.abs(r['theta_rec'] - r['theta_cl']) > 1e-6
    row = f'{energy:8g} {changed.mean():7.3f} '
    for name, key in definitions:
        hw = half_width(r[key], r['theta_true'])
        _, _, _, amp = scurve(r[key], r['theta_true'])
        sigma, err = corrected_core_sigma(r[key], r['theta_true'], train)
        comparison[name].append((sigma, err))
        row += f'   {hw:7.4f} {amp:+7.4f} {sigma:.4f}+-{err:.4f}'
    print(row)
print('changed: fraction of clusters whose position changes when the window is re-centred')

fig, (ax, axr) = plt.subplots(2, 1, figsize=(7, 7), sharex=True,
                              gridspec_kw={'height_ratios': [2, 1]})
energies = np.array(list(results.keys()))
ref = np.array(comparison['cluster'])
for name, _ in definitions:
    vals = np.array(comparison[name])
    ax.errorbar(energies, vals[:, 0], yerr=vals[:, 1], fmt='o-', ms=4, label=name)
    axr.plot(energies, vals[:, 0]/ref[:, 0], 'o-', ms=4)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_ylabel(r'core $\sigma$ after S-curve correction [cell width]')
ax.set_title(f'{config} {sample}: position definitions')
ax.legend()
axr.axhline(1, color='grey', lw=0.5)
axr.set_xlabel('E [GeV]')
axr.set_ylabel('ratio to cluster')
fig.tight_layout()
fig.savefig(f'{plotDir}/position_definitions.pdf')
plt.close(fig)


#======================================================
# Plots
#======================================================

energies = list(results.keys())

# S-curves: cluster position vs all-cells barycentre, per energy
ncol = 5
nrow = int(np.ceil(len(energies)/ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(4*ncol, 3.6*nrow), squeeze=False)
for ax, energy in zip(axs.flat, energies):
    r = results[energy]
    for key, label, color in [('theta_cl', f'cluster ({posT}x{posP} window)', 'tab:red'),
                              ('theta_all', 'all cluster cells', 'tab:blue')]:
        x, mean, err, amp = scurve(r[key], r['theta_true'])
        ax.errorbar(x, mean, yerr=err, fmt='o-', ms=3, color=color,
                    label=f'{label}: A={amp:+.3f}')
    ax.axhline(0, color='grey', lw=0.5)
    ax.axvline(0, color='grey', lw=0.5)
    ax.set_title(f'{config}, E = {energy:g} GeV')
    ax.set_xlabel(r'$\nu$ (own estimate, cell width units)')
    ax.set_ylabel(r'$\langle\theta-\theta_{true}\rangle$ / cell width')
    ax.legend(fontsize=7)
for ax in axs.flat[len(energies):]:
    ax.axis('off')
fig.tight_layout()
fig.savefig(f'{plotDir}/scurve_cluster_vs_allcells.pdf')
plt.close(fig)

# distribution of the position-window offset dT, per energy
fig, ax = plt.subplots(figsize=(7, 5))
bins = np.arange(-searchT - 0.5, searchT + 1.5)
for energy in energies:
    r = results[energy]
    ok = r['match'] < matchTolerance
    ax.hist(r['dT'][ok], bins=bins, histtype='step', density=True,
            label=f'{energy:g} GeV')
ax.set_xlabel(r'position window centre offset $\Delta T$ [theta towers]')
ax.set_ylabel('fraction of clusters')
ax.set_title(f'{config} {sample}')
ax.legend(fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(f'{plotDir}/window_offset.pdf')
plt.close(fig)

# S-curve of the cluster position split by dT
for energy in splitEnergies:
    if energy not in results:
        continue
    r = results[energy]
    ok = r['match'] < matchTolerance
    fig, ax = plt.subplots(figsize=(7, 5))
    for dT in range(-2, 3):
        m = ok & (r['dT'] == dT)
        if m.sum() < 200:
            continue
        x, mean, err, amp = scurve(r['theta_cl'], r['theta_true'], m)
        ax.errorbar(x, mean, yerr=err, fmt='o-', ms=3,
                    label=f'dT={dT:+d} ({m.mean():.0%}): A={amp:+.3f}')
    x, mean, err, amp = scurve(r['theta_all'], r['theta_true'])
    ax.plot(x, mean, 'k--', label=f'all cells: A={amp:+.3f}')
    ax.axhline(0, color='grey', lw=0.5)
    ax.axvline(0, color='grey', lw=0.5)
    ax.set_xlabel(r'$\nu$ (cluster, cell width units)')
    ax.set_ylabel(r'$\langle\theta_{cl}-\theta_{true}\rangle$ / cell width')
    ax.set_title(f'{config}, E = {energy:g} GeV, by position window offset')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{plotDir}/scurve_by_window_offset_E{energy:g}.pdf')
    plt.close(fig)

print()
print('Plots saved in', plotDir)
