#!/usr/bin/env python
# coding: utf-8

# Energy-integrated theta S-curves, layer by layer.
#
# For each ECAL barrel layer, the theta barycentre stored by
# AugmentClustersFCCee (shape parameter theta_EMB_layer_<i>) is compared to
# the true photon theta, as a function of the position inside the cell of
# that layer. Both the position-in-cell nu and the residual are expressed
# in units of the cell width of the layer, which differs between layers
# (the strip layer 1 is 4 times finer than the others).
#
# The S-curve of the full cluster theta is also shown, for reference.

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import splrep, BSpline

from scurve_common import (gridSizeTheta, mergedCellsTheta, nLayers,
                           cellWidth, position_in_cell, input_files, Sample,
                           samples_dir, setting)

#-----------------
# overall settings
#-----------------
# folder containing the samples paper_<config>/ (default: fullsim/run, for ALLEGRO in
# fullsim/ALLEGRO and the script run from direction/); option --samples-dir
samplesDir = samples_dir('../../run')
config = setting('config', 'LKrW')
# 'training'   : continuous-energy sample used to train the corrections
# 'evaluation' : all discrete-energy samples (reconstruction_energy_*.root)
#                used to evaluate them, merged
sample = setting('sample', 'training')
debug = False
maxEvents = setting('maxEvents', None)  # None: all events (per file)

# variant of the samples (suffix of the sample directories, e.g. 'recentered_theta'; see input_files)
sampleTag = setting('sampleTag', '')
inputFiles = input_files(config, sample, sampleTag, samplesDir=samplesDir)
if sample == 'training':
    plotDir = 'plots/' + config + '/layers/'
else:
    plotDir = 'plots/' + config + '/layers_evaluation/'

# Layer selection: minimum fraction of the cluster energy in the layer,
# so that the layer barycentre is meaningful
minEnergyFraction = setting('minEnergyFraction', 0.02)

# S-curve from mean residual in bins of nu. Residuals beyond
# maxResidual (in units of the layer cell width) are excluded from the
# mean: the far tails are not related to the position in the cell and
# would otherwise dominate the bin means.
nbins = 50
maxResidual = 1.0
minEntries = 20
splineSmoothing = 0.0003

# Layers shown in the overlay plots: the presampler (layer 0) is excluded,
# as very few clusters pass the energy-fraction cut there
minLayerOverlay = 1


# ============================================================
# Helper functions
# ============================================================

def make_scurve(xvalues, yvalues, nbins=50, xmin=-0.5, xmax=0.5,
                min_entries=20, smoothing=0.0001):
    """
    Mean y in bins of x, and a smoothing spline through the bin means,
    extended periodically by one cell on each side to help at the edges
    (same approach as in s-shape-correction-2d.py).
    Returns spline, bin centres, bin means, bin errors, bin entries.
    """
    binedges = np.linspace(xmin, xmax, nbins + 1)
    binx = 0.5*(binedges[:-1] + binedges[1:])
    n, _ = np.histogram(xvalues, bins=binedges)
    s1, _ = np.histogram(xvalues, bins=binedges, weights=yvalues)
    s2, _ = np.histogram(xvalues, bins=binedges, weights=yvalues**2)
    mean = np.full(nbins, np.nan)
    err = np.full(nbins, np.nan)
    valid = n >= min_entries
    mean[valid] = s1[valid]/n[valid]
    err[valid] = np.sqrt((s2[valid]/n[valid] - mean[valid]**2)/n[valid])
    x = binx[valid]
    y = mean[valid]
    if len(x) < 4:
        return None, binx, mean, err, n
    x_ext = np.concatenate((x - 1.0, x, x + 1.0))
    y_ext = np.concatenate((y, y, y))
    spline = BSpline(*splrep(x_ext, y_ext, s=smoothing))
    return spline, binx, mean, err, n

def scurve_summary(spline, binx, mean):
    """
    S(0), and the position of the zero crossing closest to nu = 0.
    """
    if spline is None:
        return np.nan, np.nan
    s0 = float(spline(0.0))
    xs = np.linspace(-0.4, 0.4, 8001)
    ys = spline(xs)
    idx = np.where(np.sign(ys[:-1]) != np.sign(ys[1:]))[0]
    if len(idx) == 0:
        return s0, np.nan
    i = idx[np.argmin(np.abs(xs[idx]))]
    x0 = xs[i] - ys[i]*(xs[i+1] - xs[i])/(ys[i+1] - ys[i])
    return s0, x0

def plot_scurve_2d(nu, res, spline, binx, mean, err, title, xlabel, ylabel,
                   filename):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist2d(nu, res, bins=[nbins, 100],
              range=[[-0.5, 0.5], [-maxResidual, maxResidual]],
              cmin=1, cmap='viridis')
    ax.errorbar(binx, mean, yerr=err, fmt='o', color='red', markersize=3,
                label='mean')
    if spline is not None:
        xs = np.linspace(-0.5, 0.5, 501)
        ax.plot(xs, spline(xs), color='white', lw=1.5, label='spline')
    ax.axhline(0, color='grey', lw=0.5)
    ax.axvline(0, color='grey', lw=0.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


#======================================================
# Read the input sample(s)
#======================================================

os.makedirs(plotDir, exist_ok=True)

data = Sample(inputFiles, maxEvents)
p_part = data.p_part
theta_part = data.theta_part
theta_cl = data.theta_cl
param = data.param


#======================================================
# S-curve of the full cluster theta
#======================================================

res_cl = (theta_cl - theta_part)/cellWidth
sel = np.abs(res_cl) < maxResidual
nu_cl = position_in_cell(theta_cl, 4)
spline, binx, mean, err, n = make_scurve(
    nu_cl[sel], res_cl[sel], nbins=nbins, min_entries=minEntries,
    smoothing=splineSmoothing)
s0, x0 = scurve_summary(spline, binx, mean)
print()
print('Full cluster theta (units of %.6f rad):' % cellWidth)
print(f'  S(0) = {s0:+.4f}, zero crossing at nu = {x0:+.4f}')
plot_scurve_2d(
    nu_cl[sel], res_cl[sel], spline, binx, mean, err,
    f'{config}, cluster theta',
    r'$\nu$ (cluster, cell width units)',
    r'$(\theta_{cl}-\theta_{true})$ / cell width',
    f'{plotDir}/scurve_cluster.pdf')


#======================================================
# S-curves layer by layer
#======================================================

print()
print('Per-layer S-curves (nu and residual in units of the layer cell width):')
print(f'  {"layer":>5s} {"merge":>5s} {"width":>9s} {"N":>8s} '
      f'{"S(0)":>8s} {"zero@nu":>8s} {"min S":>8s} {"max S":>8s} {"nu=0 frac":>9s}')
layer_curves = {}
for layer in range(nLayers):
    nmerged = mergedCellsTheta[layer]
    width = nmerged*gridSizeTheta
    efrac = param(f'energy_fraction_EMB_layer_{layer}')
    theta_layer = param(f'theta_EMB_layer_{layer}')
    good = (efrac > minEnergyFraction) & (theta_layer > 0)
    nu = position_in_cell(theta_layer[good], nmerged)
    res = (theta_layer[good] - theta_part[good])/width
    sel = np.abs(res) < maxResidual
    spline, binx, mean, err, n = make_scurve(
        nu[sel], res[sel], nbins=nbins, min_entries=minEntries,
        smoothing=splineSmoothing)
    s0, x0 = scurve_summary(spline, binx, mean)
    layer_curves[layer] = (spline, binx, mean, err, width)
    # fraction of clusters whose barycentre in this layer is exactly at a
    # cell centre, i.e. all the layer energy in one theta cell
    frac_centre = np.mean(np.abs(nu) < 1e-4) if len(nu) else np.nan
    print(f'  {layer:5d} {nmerged:5d} {width:9.6f} {sel.sum():8d} '
          f'{s0:+8.4f} {x0:+8.4f} {np.nanmin(mean):+8.4f} {np.nanmax(mean):+8.4f} '
          f'{frac_centre:9.3f}')
    if sel.sum() < minEntries:
        continue
    plot_scurve_2d(
        nu[sel], res[sel], spline, binx, mean, err,
        f'{config}, layer {layer} ({nmerged} merged cells, '
        f'width {width*1e3:.2f} mrad)',
        r'$\nu_{layer}$ (layer cell width units)',
        r'$(\theta_{layer}-\theta_{true})$ / layer cell width',
        f'{plotDir}/scurve_layer_{layer}.pdf')

# overlay of all layers, in units of the layer cell width (shape) and in
# units of the reference cell width (absolute size of the bias).
# Bin means rather than splines: in the layers where many clusters have all
# their energy in one theta cell, the S-curve has a step at nu = 0 that a
# smoothing spline cannot follow without ringing.
for units in ['layer', 'reference']:
    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.get_cmap('viridis')
    for layer, (spline, binx, mean, err, width) in layer_curves.items():
        if layer < minLayerOverlay or not np.any(np.isfinite(mean)):
            continue
        scale = 1.0 if units == 'layer' else width/cellWidth
        ax.plot(binx, scale*mean, marker='o', markersize=2,
                color=cmap(layer/(nLayers - 1)),
                lw=2 if layer == 1 else 1, label=f'layer {layer}')
    ax.axhline(0, color='grey', lw=0.5)
    ax.axvline(0, color='grey', lw=0.5)
    ax.set_xlabel(r'$\nu_{layer}$ (layer cell width units)')
    if units == 'layer':
        ax.set_ylabel(r'$\langle\theta_{layer}-\theta_{true}\rangle$ / layer cell width')
    else:
        ax.set_ylabel(r'$\langle\theta_{layer}-\theta_{true}\rangle$ / %.2f mrad'
                      % (cellWidth*1e3))
    ax.set_title(f'{config}: S-curves per layer')
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(f'{plotDir}/scurve_layers_{units}_units.pdf')
    plt.close(fig)

print()
print('Plots saved in', plotDir)
