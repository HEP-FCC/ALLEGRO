#!/usr/bin/env python
# coding: utf-8

# Decomposition of the cluster theta S-curve into per-layer contributions.
#
# The cluster position is the linear energy-weighted mean of the cell
# (x, y, z) positions (CreateCaloClustersSlidingWindowFCCee). To first
# order in the angular spread, the theta of that mean is
#     theta_cl ~ sum_L w_L theta_L,   w_L = f_L r_L / sum_K f_K r_K
# with f_L the energy fraction, r_L the radius and theta_L the barycentre of
# layer L (r_L enters because the mean is over positions, not angles).
# Hence
#     theta_cl - theta_true ~ sum_L w_L (theta_L - theta_true)
# and the mean of each term in bins of the cluster nu is the contribution
# of layer L to the cluster S-curve.
#
# This needs LINEAR per-layer barycentres (thetaRecalcWeights = [-1]*11 in
# AugmentClustersFCCee); with log weights theta_L is not the quantity that
# enters the cluster position.
#
# The layer radii are the geometric mid-radii of the layers when known
# for the detector (scurve_common.layerRadiusEdges); otherwise they are
# fitted from the data, r_cl = sum_L f_L r_L. The fit is always done as a
# cross-check (for LArPb it agrees with the geometry within a few mm).
#
# clusterPosition = 'allcells' replaces the stored cluster position (posT x
# posP sliding-window position window) by the linear barycentre of all the
# cluster cells, i.e. the same cells as the per-layer quantities, taken from
# the cache of s-shape-cells.py (run it first). With it the relation holds
# at all energies; with the stored position it fails below a few GeV, where
# the position window is often off-centre.

import os
import numpy as np
import matplotlib.pyplot as plt

from scurve_common import (nLayers, cellWidth, position_in_cell,
                           layer_mid_radii, input_files, Sample, samples_dir, setting)

#-----------------
# overall settings
#-----------------
# folder containing the samples paper_<config>/ (default: fullsim/run, for ALLEGRO in
# fullsim/ALLEGRO and the script run from direction/); option --samples-dir
samplesDir = samples_dir('../../run')
config = setting('config', 'LArPb')
sample = setting('sample', 'evaluation')
# 'stored'  : cluster position stored in the clusters
# 'allcells': linear barycentre of all the cluster cells (evaluation sample
#             only, needs the cache of s-shape-cells.py)
clusterPosition = setting('clusterPosition', 'stored')
# variant of the samples (suffix of the sample directories, e.g. 'recentered_theta'; see input_files)
sampleTag = setting('sampleTag', '')
maxEvents = setting('maxEvents', None)  # None: all events (per file)

# Groups of true photon energy [GeV] in which the decomposition is done
energyGroups = [
    ('all', 0., 1e9),
    ('E <= 1 GeV', 0., 1.5),
    ('5-20 GeV', 4., 25.),
    ('30-100 GeV', 25., 1e9),
]
# for the discrete-energy samples, also one group per energy
perEnergyGroups = setting('perEnergyGroups', True)

# Profiles in bins of the cluster nu. Residuals beyond maxResidual (in
# units of cell width) are excluded from the means, as in the other
# S-curve studies.
nbins = 20
maxResidual = 1.0

positionSuffix = '' if clusterPosition == 'stored' else '_' + clusterPosition
plotDir = 'plots/' + config + '/decomposition_' + sample + (('_' + sampleTag) if sampleTag else '') + positionSuffix + '/'
cellsCacheDir = 'results/cells_' + config + '_' + sample + (('_' + sampleTag) if sampleTag else '') + '/'
positionLabel = {'stored': 'cluster', 'allcells': 'all cluster cells'}[clusterPosition]


# ============================================================
# Helper functions
# ============================================================

def profile(nu, y, nbins):
    """Mean of y (one or more columns) in bins of nu in [-0.5, 0.5)."""
    edges = np.linspace(-0.5, 0.5, nbins + 1)
    idx = np.clip(np.digitize(nu, edges) - 1, 0, nbins - 1)
    n = np.bincount(idx, minlength=nbins)
    y2 = y.reshape(len(y), -1)
    means = np.stack([np.bincount(idx, weights=y2[:, k], minlength=nbins)/n
                      for k in range(y2.shape[1])], axis=1)
    return 0.5*(edges[:-1] + edges[1:]), means.squeeze()

def sin_amplitude(nu, y):
    """
    Amplitude of the sin(2 pi nu) component of y(nu): a one-number summary
    of an S-curve, negative for a barycentre pulled towards the cell centre.
    """
    s = np.sin(2*np.pi*nu)
    return np.mean(y*s)/np.mean(s*s)


#======================================================
# Read the sample and build the per-layer contributions
#======================================================

os.makedirs(plotDir, exist_ok=True)

inputFiles = input_files(config, sample, sampleTag, samplesDir=samplesDir)
data = Sample(inputFiles, maxEvents)

# cluster position used for the S-curve
theta_pos = data.theta_cl
if clusterPosition == 'allcells':
    if sample != 'evaluation' or maxEvents is not None:
        raise RuntimeError("clusterPosition = 'allcells' needs the full evaluation sample")
    cached = []
    for filename in inputFiles:
        energy = int(filename.split('energy_')[1].split('_')[0])/1000.
        cached.append(np.load(f'{cellsCacheDir}/cells_energy_{energy:g}.npz'))
    theta_cl_cache = np.concatenate([c['theta_cl'] for c in cached])
    # same events in the same order as the shape parameters
    if (len(theta_cl_cache) != len(data.theta_cl) or
            not np.allclose(theta_cl_cache, data.theta_cl, atol=1e-7)):
        raise RuntimeError(f'Cache in {cellsCacheDir} not aligned with the sample')
    theta_pos = np.concatenate([c['theta_all'] for c in cached])

# groups shown in the summary plot of the shares (not the per-energy ones)
summaryGroups = [label for label, _, _ in energyGroups]
if sample == 'evaluation' and perEnergyGroups:
    for energy in np.unique(np.round(data.p_part, 3)):
        energyGroups.append((f'{energy:g} GeV', 0.99*energy, 1.01*energy))

f = np.stack([data.param(f'energy_fraction_EMB_layer_{L}')
              for L in range(nLayers)], axis=1)
theta_layer = np.stack([data.param(f'theta_EMB_layer_{L}')
                        for L in range(nLayers)], axis=1)

# layer radii: geometry if known, otherwise fitted from r_cl = sum_L f_L r_L
r_fit, _, _, _ = np.linalg.lstsq(f, data.r_cl, rcond=None)
r_geo = layer_mid_radii(config)
print()
print('Fitted layer radii [mm]:   ', ' '.join(f'{r:6.0f}' for r in r_fit))
if r_geo is not None:
    print('Geometric mid-radii [mm]:  ', ' '.join(f'{r:6.0f}' for r in r_geo))
    r_layer = r_geo
else:
    print(f'WARNING: no layer geometry for {config}, using the fitted radii')
    r_layer = r_fit
print('RMS of r_cl - sum f_L r_L: %.1f mm (fit), %.1f mm (used)'
      % (np.std(data.r_cl - f @ r_fit), np.std(data.r_cl - f @ r_layer)))

w = f*r_layer
w /= w.sum(axis=1, keepdims=True)

# contribution of each layer to theta_cl - theta_true, in units of cell
# width; layers without energy have f = 0 and theta_layer = 0
contrib = np.where(f > 0, w*(theta_layer - data.theta_part[:, None]), 0.)/cellWidth

res_cl = (theta_pos - data.theta_part)/cellWidth
res_pred = contrib.sum(axis=1)
nu_cl = position_in_cell(theta_pos, 4)


#======================================================
# Decomposition in groups of energy
#======================================================

shares = {}
for label, emin, emax in energyGroups:
    sel = ((data.p_part >= emin) & (data.p_part < emax) &
           (np.abs(res_cl) < maxResidual))
    if sel.sum() == 0:
        continue
    nu = nu_cl[sel]

    d = res_pred[sel] - res_cl[sel]
    a_cl = sin_amplitude(nu, res_cl[sel])
    a_pred = sin_amplitude(nu, res_pred[sel])
    a_layer = np.array([sin_amplitude(nu, contrib[sel][:, L])
                        for L in range(nLayers)])
    shares[label] = a_layer/a_pred

    print()
    print(f'{label}: {sel.sum()} clusters')
    print(f'  theta_pred - theta_cl [cell width]: median {np.median(d):+.4f}, '
          f'16-84% half-width {0.5*np.diff(np.percentile(d, [16, 84]))[0]:.4f}')
    print(f'  S-curve sin amplitude: {positionLabel} {a_cl:+.4f}, '
          f'sum of layers {a_pred:+.4f} (ratio {a_pred/a_cl:.2f})')
    print('  share of the sum by layer: ' +
          ' '.join(f'L{L} {100*a_layer[L]/a_pred:.1f}%' for L in range(nLayers)))
    print('  mean weight w_L:           ' +
          ' '.join(f'L{L} {w[sel][:, L].mean():.3f}' for L in range(nLayers)))

    # S-curve of the cluster, sum of the layers, and the contributions,
    # stacked separately for positive and negative values
    binx, s_cl = profile(nu, res_cl[sel], nbins)
    _, s_pred = profile(nu, res_pred[sel], nbins)
    _, c = profile(nu, contrib[sel], nbins)

    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.get_cmap('viridis')
    width = 1.0/nbins
    pos = np.zeros(nbins)
    neg = np.zeros(nbins)
    for L in range(nLayers):
        ypos = np.clip(c[:, L], 0, None)
        yneg = np.clip(c[:, L], None, 0)
        color = cmap(L/(nLayers - 1))
        ax.bar(binx, ypos, width, bottom=pos, color=color, label=f'layer {L}')
        ax.bar(binx, yneg, width, bottom=neg, color=color)
        pos += ypos
        neg += yneg
    ax.plot(binx, s_pred, color='red', lw=2, label='sum of layers')
    ax.plot(binx, s_cl, 'ko', markersize=4, label=positionLabel)
    ax.axhline(0, color='grey', lw=0.5)
    ax.set_xlabel(r'$\nu$ (' + positionLabel + ', cell width units)')
    ax.set_ylabel(r'$\langle\theta-\theta_{true}\rangle$ / cell width')
    ax.set_title(f'{config} {sample}, {positionLabel}, {label}')
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    tag = label.replace(' ', '').replace('<=', 'le').replace('-', '_')
    fig.savefig(f'{plotDir}/decomposition_{tag}.pdf')
    plt.close(fig)

# share of the S-curve by layer, per energy group
fig, ax = plt.subplots(figsize=(7, 5))
for label, share in shares.items():
    if label not in summaryGroups:
        continue
    ax.plot(range(nLayers), 100*share, marker='o', label=label)
ax.axhline(0, color='grey', lw=0.5)
ax.set_xlabel('layer')
ax.set_ylabel('share of the S-curve amplitude [%]')
ax.set_title(f'{config} {sample}, {positionLabel}')
ax.legend()
fig.tight_layout()
fig.savefig(f'{plotDir}/decomposition_shares.pdf')
plt.close(fig)


# Closure of the decomposition vs energy: S-curve amplitudes of the
# position and of the sum of the layers, and width of the per-event
# difference, for
# the position used and, with 'allcells', also for the stored position
if sample == 'evaluation' and perEnergyGroups:
    positions = [(positionLabel, theta_pos)]
    if clusterPosition != 'stored':
        positions.append(('cluster', data.theta_cl))
    energies = np.unique(np.round(data.p_part, 3))
    fig, (ax_amp, ax_width) = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    print()
    for name, theta in positions:
        res = (theta - data.theta_part)/cellWidth
        nu_pos = position_in_cell(theta, 4)
        amp_pos, amp_sum, widths = [], [], []
        for energy in energies:
            sel = (np.abs(data.p_part - energy) < 0.01*energy) & (np.abs(res) < maxResidual)
            amp_pos.append(sin_amplitude(nu_pos[sel], res[sel]))
            amp_sum.append(sin_amplitude(nu_pos[sel], res_pred[sel]))
            d = res_pred[sel] - res[sel]
            widths.append(0.5*np.diff(np.percentile(d, [16, 84]))[0])
        ratios = np.array(amp_sum)/np.array(amp_pos)
        print(f'closure, {name}: ratio ' + ' '.join(f'{r:.2f}' for r in ratios) +
              ' | width ' + ' '.join(f'{x:.4f}' for x in widths))
        line, = ax_amp.plot(energies, amp_pos, 'o', label=f'{name}')
        ax_amp.plot(energies, amp_sum, '-', color=line.get_color(),
                    label=f'sum of layers, for {name}')
        ax_width.plot(energies, widths, 'o-', color=line.get_color(), label=name)
    ax_amp.axhline(0, color='grey', lw=0.5)
    ax_amp.set_ylabel(r'S-curve amplitude (sin 2$\pi\nu$) [cell width]')
    ax_amp.set_title(f'{config} {sample}: closure of the decomposition')
    ax_amp.legend(fontsize=8)
    ax_width.set_xscale('log')
    ax_width.set_yscale('log')
    ax_width.set_xlabel('E [GeV]')
    ax_width.set_ylabel('per-event difference,\n16-84% half width [cell width]')
    fig.tight_layout()
    fig.savefig(f'{plotDir}/decomposition_closure.pdf')
    plt.close(fig)

print()
print('Plots saved in', plotDir)
