#!/usr/bin/env python
# coding: utf-8

# Parametrisation of the theta S-curve of each ECAL barrel layer, to correct
# the per-layer barycentres theta_EMB_layer_<i> (e.g. in AugmentClustersFCCee).
#
# For each layer L the residual r_L = (theta_L - theta_true)/W_L, in units
# of the cell width W_L of that layer, is fitted as a function of the
# position nu_L of the measured barycentre inside the cell:
#
#     r_L = sum_n [ b_n(x) sin(2 pi n nu_L) + c_n(x) cos(2 pi n nu_L) ]
#
# with b_n, c_n linear in a set of variables x (1, log E_cl, |cos theta|,
# cos theta, ...). The energy dependence can also be piecewise linear in
# log E_cl, with nodes logENodes: variables 'hat<k>' are the hat functions
# of the nodes (linear interpolation between them, constant outside), and
# 'hat<k>*abscos' their products with |cos theta|. The sine terms describe the usual odd S-curve; the
# cosine terms, if used, an asymmetry. The fit is a linear least-squares
# fit on the training sample (residuals within +-maxResidual); the models
# are compared on the independent evaluation samples by the S-curve that
# remains after the correction, energy by energy.
#
# The coefficients of the chosen model are written to a JSON file:
#   {"geometry": {"grid_size_theta": ..., "offset_theta": ...},
#    "reconstruction": {"collection": ..., "clustering": {"type": ..., "name": ...,
#                       "properties": {...}}, "tower_tool": {...}, "augment": {...},
#                       "key4hep_stacks": [...]},
#    "model": {"name": ..., "ridge": ..., "energy_nodes_GeV": [...]},
#    "layers": {"<L>": {"merged_cells": m, "cell_width": W_L,
#                       "terms": [{"function": "sin", "harmonic": n,
#                                  "variables": [...], "coefficients": [...]},
#                                 ...]}}}
# (geometry = grid_size_theta and offset_theta of the segmentation, which fix
# nu_L; layers not listed are not corrected) and the correction is
# theta_L,corr = theta_L - W_L * sum_terms sin(2 pi n nu_L) * (coefficients . variables).
# Only sin terms can be written (and are read by AugmentClustersFCCee): the
# theta cells are symmetric around pi/2, so theta -> pi - theta flips the
# sign of nu_L and of the bias, which cos terms with an amplitude even in
# cos theta would not do.
# Requires LINEAR per-layer weights (thetaRecalcWeights = [-1]*11).

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import splrep, splev

from scurve_common import (gridSizeTheta, offsetTheta, mergedCellsTheta, nLayers,
                           position_in_cell, input_files, reconstruction_settings, Sample,
                           samples_dir, setting)

#-----------------
# overall settings
#-----------------
# folder containing the samples paper_<config>/ (default: fullsim/run, for ALLEGRO in
# fullsim/ALLEGRO and the script run from direction/); option --samples-dir
samplesDir = samples_dir('../../run')
config = setting('config', 'LArPb')
# samples: '' = standard sliding-window clusters, 'recentered_theta' = position
# window re-centred in theta (recentrePositionWindow = True), 'recentered' = in
# theta and phi. The tag is appended to the output names; the reconstruction
# settings of the clusters (read from the metadata of the files) are written
# to the JSON file, so that the reconstruction can check that they match.
sampleTag = setting('sampleTag', '')
# fit on the 0.1-200 GeV training sample (training_reconstruction_0to200)
# instead of the 0.1-105 GeV one, with an energy node at 200 GeV; the
# evaluation samples include 135 and 180 GeV if present
highEnergy = setting('highEnergy', False)
outputTag = config + (('_' + sampleTag) if sampleTag else '') + ('_0to200' if highEnergy else '')
layers = list(range(1, nLayers))   # the presampler (layer 0) is skipped
minEnergyFraction = setting('minEnergyFraction', 0.02)
maxResidual = setting('maxResidual', 1.0)
nbinsNu = setting('nbinsNu', 20)

# nodes in E_cl [GeV] for the piecewise-linear energy dependence (with
# highEnergy, a last node at 200 GeV is added to each list)
highNodes = [105., 200.] if highEnergy else [105.]
energyNodes = [0.2, 0.5, 1., 2., 5., 10., 20., 50.] + highNodes
energyNodes6 = [0.3, 1., 3., 10., 30.] + highNodes
energyNodes4 = [0.3, 3., 30.] + highNodes

def hats(nodes):
    return [f'hat{k}' for k in range(len(nodes))]

def with_abscos(names):
    return names + [h + '*abscos' for h in names]

# Candidate models. Keys:
#   sin        : sine harmonics, a list or a dict per layer with a 'default'
#   cos        : cosine harmonics (asymmetric part)
#   nodes      : energy nodes of the hat functions (default energyNodes)
#   variables  : variables multiplying each harmonic
#   variables_by_harmonic : optional {n: variables} overriding 'variables'
#   skip_layers: layers left uncorrected
#   ridge      : the fit minimises |A c - r|^2 + ridge * N * |c|^2 (N
#                events), pulling towards zero the coefficients not
#                constrained by the data (e.g. low-energy nodes, deep layers)
mixed = {2: [1, 2, 3, 4], 3: [1, 2, 3, 4], 'default': [1, 2]}
mixed3 = {2: [1, 2, 3], 3: [1, 2, 3], 'default': [1, 2]}
models = {
    # reference: more harmonics where the shower is narrow compared to the
    # cell (layers 2-3, S-curve closest to a sawtooth), |cos theta| per node
    'ref': dict(sin=mixed, cos=[], variables=with_abscos(hats(energyNodes)), ridge=1e-3),
    # |cos theta| only in the first harmonic
    'cos1': dict(sin=mixed, cos=[], variables=hats(energyNodes),
                 variables_by_harmonic={1: with_abscos(hats(energyNodes))}, ridge=1e-3),
    # ... and 6 energy nodes
    'cos1_n6': dict(sin=mixed, cos=[], nodes=energyNodes6, variables=hats(energyNodes6),
                    variables_by_harmonic={1: with_abscos(hats(energyNodes6))}, ridge=1e-3),
    # ... with a single |cos theta| term instead of one per node
    'cosg_n6': dict(sin=mixed, cos=[], nodes=energyNodes6, variables=hats(energyNodes6),
                    variables_by_harmonic={1: hats(energyNodes6) + ['abscos']}, ridge=1e-3),
    # ... no correction in layers 8-10
    'cosg_n6_skip': dict(sin=mixed, cos=[], nodes=energyNodes6, variables=hats(energyNodes6),
                         variables_by_harmonic={1: hats(energyNodes6) + ['abscos']},
                         skip_layers=[8, 9, 10], ridge=1e-3),
    # ... 3 harmonics in layers 2-3
    'cosg_n6_skip_h3': dict(sin=mixed3, cos=[], nodes=energyNodes6, variables=hats(energyNodes6),
                            variables_by_harmonic={1: hats(energyNodes6) + ['abscos']},
                            skip_layers=[8, 9, 10], ridge=1e-3),
    # ... no theta dependence at all
    'n6_skip_nocos': dict(sin=mixed, cos=[], nodes=energyNodes6, variables=hats(energyNodes6),
                          skip_layers=[8, 9, 10], ridge=1e-3),
    # no theta dependence, all layers
    'n6_nocos': dict(sin=mixed, cos=[], nodes=energyNodes6, variables=hats(energyNodes6), ridge=1e-3),
    # no theta dependence, layers 1-8, 3 harmonics in layers 2-3
    'n6_nocos_skip910_h3': dict(sin=mixed3, cos=[], nodes=energyNodes6, variables=hats(energyNodes6),
                                skip_layers=[9, 10], ridge=1e-3),
    # no theta dependence, 4 energy nodes, layers 1-8
    'n4_nocos_skip910': dict(sin=mixed, cos=[], nodes=energyNodes4, variables=hats(energyNodes4),
                             skip_layers=[9, 10], ridge=1e-3),
    'n6_nocos_skip910': dict(sin=mixed, cos=[], nodes=energyNodes6, variables=hats(energyNodes6),
                             skip_layers=[9, 10], ridge=1e-3),
}
if highEnergy:
    # without the 200 GeV node (amplitudes constant above 105 GeV), for comparison
    models['n6_nocos_skip910_no200'] = dict(sin=mixed, cos=[], nodes=energyNodes6[:-1],
                                            variables=hats(energyNodes6[:-1]),
                                            skip_layers=[9, 10], ridge=1e-3)
chosenModel = setting('chosenModel', 'n6_nocos_skip910')  # written to the JSON file

outputFile = f'results/layer_scurve_{outputTag}.json'

# Alternative: table of the S-curve on a grid in (nu, energy node, |cos
# theta| node), from kernel-weighted means in nu bins smoothed with a
# periodic cubic spline, applied with bilinear interpolation (periodic in
# nu, piecewise linear between the energy and |cos theta| nodes).
tableNuBins = 25          # bins for the means
tableNuGrid = 100         # grid on which the smoothed curve is stored
tableCosNodes = [0.38]   # |cos theta| nodes; one node = no theta dependence (with 3 nodes,
                          # [0.0, 0.38, 0.77], the statistics per profile is too low)
tableMinWeight = 50.      # bins with less (kernel) weight are not used
tableMinBins = 22         # profiles with fewer usable bins are set to zero;
                          # the missing bins of the others are interpolated
tableOutputFile = f'results/layer_scurve_table_{outputTag}.json'
plotDir = (f'plots/{config}/layer_fit' + (('_' + sampleTag) if sampleTag else '') +
           ('_0to200' if highEnergy else '') + '/')


# ============================================================
# Helper functions
# ============================================================

def hat(k, loge, logENodes):
    """Hat function of node k: piecewise-linear interpolation weight,
    constant beyond the first and last nodes."""
    loge = np.clip(loge, logENodes[0], logENodes[-1])
    w = np.zeros_like(loge)
    if k > 0:
        left = (loge >= logENodes[k-1]) & (loge <= logENodes[k])
        w[left] = (loge[left] - logENodes[k-1])/(logENodes[k] - logENodes[k-1])
    if k < len(logENodes) - 1:
        right = (loge >= logENodes[k]) & (loge <= logENodes[k+1])
        w[right] = (logENodes[k+1] - loge[right])/(logENodes[k+1] - logENodes[k])
    if k == 0:
        w[loge <= logENodes[0]] = 1.
    return w

def variables(name, e_cl, theta, frac, logENodes=np.log(energyNodes)):
    """Value of a variable on which the S-curve coefficients depend."""
    if '*' in name:
        a, b = name.split('*')
        return (variables(a, e_cl, theta, frac, logENodes) *
                variables(b, e_cl, theta, frac, logENodes))
    if name.startswith('hat'):
        return hat(int(name[3:]), np.log(e_cl), logENodes)
    if name == 'frac':
        return frac
    if name == '1':
        return np.ones_like(e_cl)
    if name == 'logE':
        return np.log(e_cl)
    if name == 'logE2':
        return np.log(e_cl)**2
    if name == 'abscos':
        return np.abs(np.cos(theta))
    if name == 'cos':
        return np.cos(theta)
    raise ValueError(f'Unknown variable {name}')

def sin_harmonics(model, layer):
    """Sine harmonics of a model for a layer (a list, or a dict per layer)."""
    sin = model['sin']
    if isinstance(sin, dict):
        return sin.get(layer, sin['default'])
    return sin

def terms(model, layer):
    """List of (function, harmonic, variables) of a model for a layer."""
    by_n = model.get('variables_by_harmonic', {})
    out = [('sin', n, by_n.get(n, model['variables'])) for n in sin_harmonics(model, layer)]
    out += [('cos', n, model['variables']) for n in model['cos']]
    return out

def n_parameters(model, layer):
    if layer in model.get('skip_layers', []):
        return 0
    return sum(len(v) for _, _, v in terms(model, layer))

def design_matrix(model, nu, e_cl, theta, frac, layer):
    """Columns: for each harmonic term, each of its variables times sin/cos."""
    lognodes = np.log(model.get('nodes', energyNodes))
    columns = []
    for function, n, names in terms(model, layer):
        x = np.stack([variables(v, e_cl, theta, frac, lognodes) for v in names], axis=1)
        f = np.sin if function == 'sin' else np.cos
        columns.append(x*f(2*np.pi*n*nu)[:, None])
    return np.concatenate(columns, axis=1)

def predict(model, coef, nu, e_cl, theta, frac, layer):
    """Model prediction, zero for the layers not corrected."""
    if coef is None:
        return np.zeros_like(nu)
    return design_matrix(model, nu, e_cl, theta, frac, layer) @ coef

def layer_inputs(data, layer):
    """nu, residual (layer cell width units), cluster energy and theta of
    the clusters with enough energy in the layer."""
    m = mergedCellsTheta[layer]
    width = m*gridSizeTheta
    frac = data.param(f'energy_fraction_EMB_layer_{layer}')
    theta = data.param(f'theta_EMB_layer_{layer}')
    sel = (frac > minEnergyFraction) & (theta > 0)
    nu = position_in_cell(theta[sel], m)
    res = (theta[sel] - data.theta_part[sel])/width
    return nu, res, data.e_cl[sel], theta[sel], frac[sel], data.p_part[sel], width

def profile(nu, y):
    edges = np.linspace(-0.5, 0.5, nbinsNu + 1)
    idx = np.clip(np.digitize(nu, edges) - 1, 0, nbinsNu - 1)
    n = np.bincount(idx, minlength=nbinsNu)
    with np.errstate(invalid='ignore'):
        mean = np.bincount(idx, weights=y, minlength=nbinsNu)/n
    return 0.5*(edges[:-1] + edges[1:]), mean

def remaining_scurve(nu, y):
    """RMS over nu of the mean residual: 0 for a flat profile."""
    _, mean = profile(nu, y)
    return float(np.sqrt(np.nanmean(mean**2)))

def statistical_floor(nu, y):
    """Value of remaining_scurve expected from the statistical fluctuations
    of the bin means alone: RMS over nu of their standard errors."""
    edges = np.linspace(-0.5, 0.5, nbinsNu + 1)
    idx = np.clip(np.digitize(nu, edges) - 1, 0, nbinsNu - 1)
    n = np.bincount(idx, minlength=nbinsNu)
    s1 = np.bincount(idx, weights=y, minlength=nbinsNu)
    s2 = np.bincount(idx, weights=y**2, minlength=nbinsNu)
    with np.errstate(invalid='ignore', divide='ignore'):
        var_mean = (s2/n - (s1/n)**2)/n
    return float(np.sqrt(np.nanmean(var_mean)))


#======================================================
# Fit on the training sample, test on the evaluation sample
#======================================================

os.makedirs(plotDir, exist_ok=True)
train = Sample(input_files(config, 'training', sampleTag, highEnergy, samplesDir=samplesDir))
test = Sample(input_files(config, 'evaluation', sampleTag, samplesDir=samplesDir))
# reconstruction settings of the training sample; the evaluation samples must
# have the same ones (the key4hep stack may differ)
reconstruction = reconstruction_settings(input_files(config, 'training', sampleTag, highEnergy, samplesDir=samplesDir)[0])
stacks = set(reconstruction.pop('key4hep_stacks'))
for filename in input_files(config, 'evaluation', sampleTag, samplesDir=samplesDir):
    settings = reconstruction_settings(filename)
    stacks.update(settings.pop('key4hep_stacks'))
    if settings != reconstruction:
        raise RuntimeError(f'{filename}: reconstruction settings differ from those of the training sample')
reconstruction['key4hep_stacks'] = sorted(stacks)
print('Reconstruction settings:', json.dumps(reconstruction['clustering']))
test_energies = np.unique(np.round(test.p_part, 3))

coefficients = {name: {} for name in models}
print()
print('Remaining S-curve after correction on the evaluation sample: RMS over nu')
print('of the mean residual [layer cell width], averaged over the energies')
print(f'{"layer":>5s} {"none":>8s} ' + ' '.join(f'{name:>18s}' for name in models))
summary = {}
for layer in layers:
    nu, res, e_cl, theta, frac, _, width = layer_inputs(train, layer)
    sel = np.abs(res) < maxResidual
    nu_t, res_t, e_t, th_t, f_t, p_t, _ = layer_inputs(test, layer)
    sel_t = np.abs(res_t) < maxResidual
    row = {}
    # before correction
    row['none'] = np.mean([remaining_scurve(nu_t[sel_t & (np.abs(p_t - e) < 0.01*e)],
                                            res_t[sel_t & (np.abs(p_t - e) < 0.01*e)])
                           for e in test_energies])
    for name, model in models.items():
        if layer in model.get('skip_layers', []):
            coef = None
        else:
            A = design_matrix(model, nu[sel], e_cl[sel], theta[sel], frac[sel], layer)
            ridge = model.get('ridge', 0.)
            if ridge > 0:
                coef = np.linalg.solve(A.T @ A + ridge*len(A)*np.eye(A.shape[1]), A.T @ res[sel])
            else:
                coef, *_ = np.linalg.lstsq(A, res[sel], rcond=None)
        coefficients[name][layer] = coef
        corr_t = res_t - predict(model, coef, nu_t, e_t, th_t, f_t, layer)
        row[name] = np.mean([remaining_scurve(nu_t[sel_t & (np.abs(p_t - e) < 0.01*e)],
                                              corr_t[sel_t & (np.abs(p_t - e) < 0.01*e)])
                             for e in test_energies])
    summary[layer] = row
    print(f'{layer:5d} {row["none"]:8.4f} ' + ' '.join(f'{row[name]:18.4f}' for name in models))
print(f'{"#par":>5s} {"":8s} ' + ' '.join(f'{sum(n_parameters(m, L) for L in layers):18d}'
                                         for m in models.values()))


#======================================================
# Chosen model: per-energy check and plots
#======================================================

model = models[chosenModel]
print()
print(f'Chosen model {chosenModel}: remaining S-curve per energy (before -> after [statistical floor])')
print(f'{"layer":>5s} ' + ' '.join(f'{e:>20g}' for e in test_energies))
ncol = 5
nrow = int(np.ceil(len(layers)/ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(4*ncol, 3.6*nrow), squeeze=False)
for k, layer in enumerate(layers):
    nu_t, res_t, e_t, th_t, f_t, p_t, _ = layer_inputs(test, layer)
    sel_t = np.abs(res_t) < maxResidual
    corr_t = res_t - predict(model, coefficients[chosenModel][layer], nu_t, e_t, th_t, f_t, layer)
    row = f'{layer:5d} '
    ax = axs.flat[k]
    cmap = plt.get_cmap('viridis')
    for j, e in enumerate(test_energies):
        m = sel_t & (np.abs(p_t - e) < 0.01*e)
        before = remaining_scurve(nu_t[m], res_t[m])
        after = remaining_scurve(nu_t[m], corr_t[m])
        floor = statistical_floor(nu_t[m], corr_t[m])
        row += f' {before:.3f}->{after:.3f}[{floor:.3f}]'
        if e in (1., 10., 100.):
            color = cmap(j/(len(test_energies) - 1))
            x, mb = profile(nu_t[m], res_t[m])
            _, ma = profile(nu_t[m], corr_t[m])
            ax.plot(x, mb, '--', color=color, label=f'{e:g} GeV, before')
            ax.plot(x, ma, 'o-', ms=2, color=color, label=f'{e:g} GeV, after')
    print(row)
    ax.axhline(0, color='grey', lw=0.5)
    ax.set_title(f'{config}, layer {layer}')
    ax.set_xlabel(r'$\nu_{layer}$')
    ax.set_ylabel(r'$\langle\theta_{layer}-\theta_{true}\rangle$ / layer cell width')
    ax.legend(fontsize=6)
for ax in axs.flat[len(layers):]:
    ax.axis('off')
fig.tight_layout()
fig.savefig(f'{plotDir}/layer_scurve_correction_{chosenModel}.pdf')
plt.close(fig)

# remaining S-curve per layer for all models
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(layers, [summary[L]['none'] for L in layers], 'k--o', label='no correction')
for name in models:
    ax.plot(layers, [summary[L][name] for L in layers], 'o-', ms=3, label=name)
ax.set_yscale('log')
ax.set_xlabel('layer')
ax.set_ylabel('remaining S-curve (RMS of profile) [layer cell width]')
ax.set_title(f'{config}: per-layer S-curve correction, evaluation sample')
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f'{plotDir}/layer_scurve_models.pdf')
plt.close(fig)

#======================================================
# Alternative: smoothed table in (nu, log E, |cos theta|)
#======================================================

def cos_hat(k, abscos):
    """Hat function of |cos theta| node k (constant outside the nodes)."""
    nodes = np.array(tableCosNodes)
    if len(nodes) == 1:
        return np.ones_like(abscos)
    x = np.clip(abscos, nodes[0], nodes[-1])
    w = np.zeros_like(x)
    if k > 0:
        left = (x >= nodes[k-1]) & (x <= nodes[k])
        w[left] = (x[left] - nodes[k-1])/(nodes[k] - nodes[k-1])
    if k < len(nodes) - 1:
        right = (x >= nodes[k]) & (x <= nodes[k+1])
        w[right] = (nodes[k+1] - x[right])/(nodes[k+1] - nodes[k])
    return w

def build_table(nu, res, e_cl, theta):
    """Smoothed S-curve on the grid (energy node, cos node, nu)."""
    nu_grid = (np.arange(tableNuGrid) + 0.5)/tableNuGrid - 0.5
    table = np.zeros((len(energyNodes), len(tableCosNodes), tableNuGrid))
    edges = np.linspace(-0.5, 0.5, tableNuBins + 1)
    centres = 0.5*(edges[:-1] + edges[1:])
    idx = np.clip(np.digitize(nu, edges) - 1, 0, tableNuBins - 1)
    abscos = np.abs(np.cos(theta))
    for ke in range(len(energyNodes)):
        we = hat(ke, np.log(e_cl), np.log(energyNodes))
        for kc in range(len(tableCosNodes)):
            w = we*cos_hat(kc, abscos)
            sw = np.bincount(idx, weights=w, minlength=tableNuBins)
            swy = np.bincount(idx, weights=w*res, minlength=tableNuBins)
            swy2 = np.bincount(idx, weights=w*res**2, minlength=tableNuBins)
            sw2 = np.bincount(idx, weights=w**2, minlength=tableNuBins)
            good = sw > tableMinWeight
            if good.sum() < tableMinBins:
                continue
            mean = np.zeros(tableNuBins)
            err = np.zeros(tableNuBins)
            mean[good] = swy[good]/sw[good]
            var = swy2[good]/sw[good] - mean[good]**2
            # standard error with weighted events: var * sum(w^2) / sum(w)^2
            err[good] = np.sqrt(np.maximum(var, 1e-12)*sw2[good])/sw[good]
            # missing bins: periodic linear interpolation, with a large error
            if not good.all():
                mean[~good] = np.interp(centres[~good], centres[good], mean[good], period=1.0)
                err[~good] = 10*err[good].max()
            # periodic smoothing spline, smoothing set by the number of points
            tck = splrep(centres, mean, w=1/err, per=1, s=float(tableNuBins),
                         xb=-0.5, xe=0.5)
            table[ke, kc] = splev(nu_grid, tck)
    return nu_grid, table

def apply_table(table, nu, e_cl, theta):
    """Bilinear interpolation: periodic in nu, hats in log E and |cos theta|."""
    pos = (nu + 0.5)*tableNuGrid - 0.5
    j0 = np.floor(pos).astype(int)
    t = pos - j0
    j0 %= tableNuGrid
    j1 = (j0 + 1) % tableNuGrid
    abscos = np.abs(np.cos(theta))
    out = np.zeros_like(nu)
    for ke in range(len(energyNodes)):
        we = hat(ke, np.log(e_cl), np.log(energyNodes))
        for kc in range(len(tableCosNodes)):
            w = we*cos_hat(kc, abscos)
            out += w*((1 - t)*table[ke, kc, j0] + t*table[ke, kc, j1])
    return out

tables = {}
print()
print('Smoothed table vs chosen fit: remaining S-curve averaged over energies')
print(f'{"layer":>5s} {"none":>8s} {"fit":>8s} {"table":>8s}')
for layer in layers:
    nu, res, e_cl, theta, frac, _, width = layer_inputs(train, layer)
    sel = np.abs(res) < maxResidual
    nu_grid, tables[layer] = build_table(nu[sel], res[sel], e_cl[sel], theta[sel])
    nu_t, res_t, e_t, th_t, f_t, p_t, _ = layer_inputs(test, layer)
    sel_t = np.abs(res_t) < maxResidual
    corr_t = res_t - apply_table(tables[layer], nu_t, e_t, th_t)
    summary[layer]['table'] = np.mean([remaining_scurve(nu_t[sel_t & (np.abs(p_t - e) < 0.01*e)],
                                                        corr_t[sel_t & (np.abs(p_t - e) < 0.01*e)])
                                       for e in test_energies])
    print(f'{layer:5d} {summary[layer]["none"]:8.4f} {summary[layer][chosenModel]:8.4f} '
          f'{summary[layer]["table"]:8.4f}')

print()
print('Table: remaining S-curve per energy (before -> after [statistical floor])')
print(f'{"layer":>5s} ' + ' '.join(f'{e:>20g}' for e in test_energies))
for layer in layers:
    nu_t, res_t, e_t, th_t, f_t, p_t, _ = layer_inputs(test, layer)
    sel_t = np.abs(res_t) < maxResidual
    corr_t = res_t - apply_table(tables[layer], nu_t, e_t, th_t)
    row = f'{layer:5d} '
    for e in test_energies:
        m = sel_t & (np.abs(p_t - e) < 0.01*e)
        row += (f' {remaining_scurve(nu_t[m], res_t[m]):.3f}->{remaining_scurve(nu_t[m], corr_t[m]):.3f}'
                f'[{statistical_floor(nu_t[m], corr_t[m]):.3f}]')
    print(row)

table_payload = {
    'config': config,
    'description': 'theta_L,corr = theta_L - cell_width * r_L; r_L from the table '
                   'r[energy node][|cos theta_L| node][nu grid point], interpolated '
                   'linearly and periodically in nu (grid points at (j+0.5)/n - 0.5) '
                   'and piecewise linearly in log(E_cluster/GeV) and |cos theta_L| '
                   'between the nodes (constant outside)',
    'geometry': {'grid_size_theta': gridSizeTheta, 'offset_theta': offsetTheta},
    'reconstruction': reconstruction,
    'energy_nodes_GeV': energyNodes,
    'abscos_nodes': tableCosNodes,
    'nu_grid': nu_grid.tolist(),
    'layers': {str(layer): {'merged_cells': mergedCellsTheta[layer],
                            'cell_width': mergedCellsTheta[layer]*gridSizeTheta,
                            'table': tables[layer].tolist()}
               for layer in layers},
}
with open(tableOutputFile, 'w') as f:
    json.dump(table_payload, f)
print('Table written to', tableOutputFile)

# JSON output (sin terms only, see the header)
if model['cos']:
    raise ValueError(f'model {chosenModel} has cos terms, which break the theta -> pi - theta symmetry')
payload = {
    'config': config,
    'description': 'theta_L,corr = theta_L - cell_width * r_L; '
                   'r_L = sum over the terms of the layer of sin(2 pi n nu_L) * sum_i c_i x_i, '
                   'n = harmonic, x_i = variables, c_i = coefficients; '
                   'nu_L = position of theta_L in the cell of the layer, in [-0.5, 0.5), with the '
                   'cell edges at offset_theta - grid_size_theta/2 + k * cell_width (geometry); '
                   'variables: hat<k> = piecewise-linear interpolation weight of energy node k '
                   'in log(E_cluster/GeV) (energy_nodes_GeV, constant outside the nodes), '
                   'abscos = |cos(theta_L)|, a*b = product; layers not listed are not corrected',
    'geometry': {'grid_size_theta': gridSizeTheta, 'offset_theta': offsetTheta},
    'reconstruction': reconstruction,
    'model': {'name': chosenModel, 'ridge': model.get('ridge', 0.),
              'energy_nodes_GeV': list(model.get('nodes', energyNodes))},
    'layers': {},
}
for layer in layers:
    coef = coefficients[chosenModel][layer]
    if coef is None:
        continue
    layer_terms = []
    start = 0
    for function, n, names in terms(model, layer):
        layer_terms.append({'function': function, 'harmonic': n, 'variables': names,
                            'coefficients': coef[start:start + len(names)].tolist()})
        start += len(names)
    payload['layers'][str(layer)] = {
        'merged_cells': mergedCellsTheta[layer],
        'cell_width': mergedCellsTheta[layer]*gridSizeTheta,
        'terms': layer_terms,
    }
os.makedirs(os.path.dirname(outputFile), exist_ok=True)
with open(outputFile, 'w') as f:
    json.dump(payload, f, indent=2)
# S-curves of the evaluation sample (points) with the fitted model and the
# table (lines): the model profile is the mean of the model prediction over
# the same events as the data point, since it also depends on E_cl and theta
plotEnergies = [1., 5., 20., 100.]
fig, axs = plt.subplots(nrow, ncol, figsize=(4*ncol, 3.6*nrow), squeeze=False)
cmap = plt.get_cmap('viridis')
for k, layer in enumerate(layers):
    ax = axs.flat[k]
    nu_t, res_t, e_t, th_t, f_t, p_t, _ = layer_inputs(test, layer)
    sel_t = np.abs(res_t) < maxResidual
    pred_fit = predict(model, coefficients[chosenModel][layer], nu_t, e_t, th_t, f_t, layer)
    pred_table = apply_table(tables[layer], nu_t, e_t, th_t)
    for j, e in enumerate(plotEnergies):
        m = sel_t & (np.abs(p_t - e) < 0.01*e)
        color = cmap(j/(len(plotEnergies) - 1))
        x, data_profile = profile(nu_t[m], res_t[m])
        _, fit_profile = profile(nu_t[m], pred_fit[m])
        _, table_profile = profile(nu_t[m], pred_table[m])
        ax.plot(x, data_profile, 'o', ms=3, color=color, label=f'{e:g} GeV, data')
        ax.plot(x, fit_profile, '-', color=color, label=f'{e:g} GeV, fit')
        ax.plot(x, table_profile, ':', color=color, lw=1.5, label=f'{e:g} GeV, table')
    ax.axhline(0, color='grey', lw=0.5)
    ax.set_title(f'{config}, layer {layer}')
    ax.set_xlabel(r'$\nu_{layer}$')
    ax.set_ylabel(r'$\langle\theta_{layer}-\theta_{true}\rangle$ / layer cell width')
    if k == 0:
        ax.legend(fontsize=6, ncol=2)
for ax in axs.flat[len(layers):]:
    ax.axis('off')
fig.tight_layout()
fig.savefig(f'{plotDir}/layer_scurve_data_vs_models.pdf')
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(layers, [summary[L]['none'] for L in layers], 'k--o', label='no correction')
ax.plot(layers, [summary[L][chosenModel] for L in layers], 'o-', label=f'fit ({chosenModel})')
ax.plot(layers, [summary[L]['table'] for L in layers], 's-', label='smoothed table')
ax.set_yscale('log')
ax.set_xlabel('layer')
ax.set_ylabel('remaining S-curve (RMS of profile) [layer cell width]')
ax.set_title(f'{config}: fit vs table, evaluation sample')
ax.legend()
fig.tight_layout()
fig.savefig(f'{plotDir}/layer_scurve_fit_vs_table.pdf')
plt.close(fig)

print()
print('Coefficients written to', outputFile)
print('Plots saved in', plotDir)
