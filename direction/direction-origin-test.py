#!/usr/bin/env python
# coding: utf-8

# Test of the direction regression (trained on the surface sample) on the
# discrete-energy samples with the vertex at the origin (direction-data.py
# with sample = 'origin'), each model with the cells it was trained on: all
# the ECAL barrel cells in the window (clusters_for_angle_allcells) or the
# cells of the leading cluster (final 9x17 window). The two datasets come
# from the same simulation and reconstruction (checked event by event).
# The models do not know that the photon comes from the origin: the test
# measures the pointing, i.e. z0 and d0 of the closest approach of the
# reconstructed line to the beam axis (truth 0) and theta of the direction
# (to compare with pointing.py), besides the four line parameters.
# Output: results/direction_origin_<config>.txt, plots in
# plots/<config>/direction/.

import importlib
import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scurve_common import nLayers, setting
from direction_common import (load, cluster_frame, targets, layer_features, line_fit,
                              make_inputs, build_model, angle_residuals, absolute_line,
                              line_to_beam, q68, targetNames, targetUnits)

#-----------------
# overall settings
#-----------------
config = setting('config', 'LArPb')
dataFiles = {'all': f'data/direction/{config}_origin.npz',
             'cluster': f'data/direction/{config}_origin_clustercells.npz'}
# label: (model, cells); the line fit is done with each set of cells
models = setting('models', {
    'MLP (all cells)': (f'models/direction_mlp_{config}_surface_long.pt', 'all'),
    'MLP (cluster cells)': (f'models/direction_mlp_{config}_surface_clustercells_long.pt', 'cluster'),
    'MLP+nu (all cells)': (f'models/direction_mlp_{config}_surface_nu.pt', 'all'),
    'MLP+nu (cluster cells)': (f'models/direction_mlp_{config}_surface_clustercells_nu.pt', 'cluster'),
    'MLP+nu mix (cluster cells)': (f'models/direction_mlp_{config}_mix_clustercells_nu.pt', 'cluster'),
    'MLP mix (all cells)': (f'models/direction_mlp_{config}_mix.pt', 'all'),
    'MLP+nu mix zrefl (cluster cells)': (f'models/direction_mlp_{config}_mix_clustercells_nu_zrefl.pt', 'cluster'),
    'MLP+nu surface2 zrefl (cluster cells)': (f'models/direction_mlp_{config}_mix_clustercells_nu_surface2_zrefl.pt', 'cluster'),
})
resultsFile = f'results/direction_origin_{config}.txt'
plotDir = f'plots/{config}/direction/'
# transformer (direction-transformer.py), on its cells: label: (model, cells)
transformers = setting('transformers', {
    'transformer (all cells)': (f'models/direction_transformer_{config}_surface.pt', 'all'),
    'transformer+nu (all cells)': (f'models/direction_transformer_{config}_surface_nu.pt', 'all'),
    'transformer mix (all cells)': (f'models/direction_transformer_{config}_mix.pt', 'all'),
    'transformer mix zrefl (all cells)': (f'models/direction_transformer_{config}_mix_zrefl.pt', 'all'),
    'transformer surface2 zrefl (all cells)': (f'models/direction_transformer_{config}_mix_surface2_zrefl.pt', 'all'),
})
minEnergy = setting('minEnergy', 0.4)  # GeV: the surface sample starts at 0.5 GeV
highEnergy = setting('highEnergy', 50.)  # GeV, for the theta bias vs theta


def predict(checkpointFile, X):
    ckpt = torch.load(checkpointFile, weights_only=False)
    model = build_model(X.shape[1], 4, ckpt['hidden'], ckpt.get('dropout', 0.0))
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(((X - ckpt['mean'])/ckpt['std']).astype(np.float32))).numpy()
    return out*ckpt['scale']


def predict_transformer(checkpointFile, d, G, chunk=2048):
    tr = importlib.import_module('direction-transformer')
    ckpt = torch.load(checkpointFile, weights_only=False)
    feat, layer = tr.make_cell_tokens(d)
    device = torch.device('cuda')
    model = tr.DirectionTransformer(G.shape[1], 4).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    Gs = ((G - ckpt['gmean'])/ckpt['gstd']).astype(np.float32)
    out = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for i in range(0, len(G), chunk):
            out.append(model(torch.from_numpy(feat[i:i + chunk]).to(device),
                             torch.from_numpy(layer[i:i + chunk]).to(device),
                             torch.from_numpy(Gs[i:i + chunk]).to(device)).float().cpu().numpy())
    return np.concatenate(out)*ckpt['scale']


def main():
    # models not (yet) trained are skipped
    for d in (models, transformers):
        for label in [k for k, (f, c) in d.items() if not os.path.exists(f)]:
            print(f'{label}: {d.pop(label)[0]} not found, skipped')
    inputs, transformerPreds = {}, {}
    for cells, f in dataFiles.items():
        d = load(f)
        lf = layer_features(d)
        fit = line_fit(lf)
        inputs[cells] = (fit, make_inputs(d, lf, fit), make_inputs(d, lf, fit, layerNu=True))
        for label, (modelFile, c) in transformers.items():
            if c == cells:
                # global inputs: the MLP inputs after the per-layer barycentres and widths
                layerNu = torch.load(modelFile, weights_only=False).get('layerNu', False)
                X = inputs[cells][2 if layerNu else 1]
                transformerPreds[label] = fit + predict_transformer(modelFile, d, X[:, 5*nLayers:])
        if cells == 'all':
            ref = {k: d[k] for k in ['cluster_e', 'cluster_z', 'truth_e']}
        else:
            same = np.isclose(d['cluster_e'], ref['cluster_e'], rtol=1e-6, equal_nan=True)
            print(f'events with the same leading cluster in the two datasets: {same.mean():.6f}')
        del d, lf
    d = load(dataFiles['all'])
    ok = np.isfinite(d['cluster_e'])
    y = targets(d)
    phi, rho, cot = cluster_frame(d)
    thetaTrue = np.arctan2(np.hypot(d['truth_px'], d['truth_py']), d['truth_pz'])
    thetaCl = np.arctan2(rho, d['cluster_z'])
    phiTrue = np.arctan2(d['truth_py'], d['truth_px'])
    energy = np.round(d['truth_e'], 1)
    preds = {'line fit (all cells)': inputs['all'][0], 'line fit (cluster cells)': inputs['cluster'][0]}
    for label, (f, cells) in models.items():
        fit, X, Xnu = inputs[cells]
        layerNu = torch.load(f, weights_only=False).get('layerNu', False)
        preds[label] = fit + predict(f, Xnu if layerNu else X)
    preds.update(transformerPreds)

    quantities = targetNames + ['z0', 'd0', 'theta', 'phi']
    units = targetUnits + ['mm', 'mm', 'mrad', 'mrad']
    res = {}
    for label, p in preds.items():
        r = angle_residuals(p, y, cot)
        z0, d0, theta = line_to_beam(absolute_line(p, cot))
        # azimuth of the direction: phi_cl + alpha
        dphi = np.angle(np.exp(1j*(phiTrue - phi - np.arctan(p[:, 2]))))
        res[label] = np.stack([*r.T, -z0, -d0, 1e3*(thetaTrue - theta), 1e3*dphi], axis=1)
    # reference: direction of the cluster position (assumes the origin), not corrected
    refLabel = 'cluster position (origin assumed)'
    res[refLabel] = np.full((len(y), len(quantities)), np.nan)
    res[refLabel][:, -2] = 1e3*(thetaTrue - thetaCl)
    res[refLabel][:, -1] = 1e3*np.angle(np.exp(1j*(phiTrue - phi)))

    energies = [e for e in np.unique(energy[ok]) if e > minEnergy]
    lines = []
    for i, (q, u) in enumerate(zip(quantities, units)):
        lines.append(f'{q} [{u}]: median / q68 (truth - reco) vs E [GeV]')
        lines.append(f'{"":>32s}' + ''.join(f'{e:>18g}' for e in energies))
        for label, r in res.items():
            if np.all(np.isnan(r[:, i])):
                continue
            lines.append(f'{label:>32s}' + ''.join(
                f'{np.median(r[ok & (energy == e), i]):+8.2f}/{q68(r[ok & (energy == e), i]):8.2f} '
                for e in energies))
        lines.append('')
    # bias in theta and phi vs theta (edges of the training prior in z)
    thetaEdges = np.radians(np.arange(40, 141, 10))
    highE = ok & (energy >= highEnergy)
    for q in ['theta', 'phi']:
        i = quantities.index(q)
        lines.append(f'{q} [mrad], E >= {highEnergy:g} GeV: median / q68 (truth - reco) vs true theta [deg]')
        lines.append(f'{"":>32s}' + ''.join(f'{f"{np.degrees(lo):.0f}-{np.degrees(hi):.0f}":>18s}'
                                           for lo, hi in zip(thetaEdges[:-1], thetaEdges[1:])))
        for label, r in res.items():
            cells = []
            for lo, hi in zip(thetaEdges[:-1], thetaEdges[1:]):
                m = highE & (thetaTrue >= lo) & (thetaTrue < hi)
                cells.append(f'{np.median(r[m, i]):+8.2f}/{q68(r[m, i]):8.2f} ')
            lines.append(f'{label:>32s}' + ''.join(cells))
        lines.append('')
    text = '\n'.join(lines)
    print(text)
    with open(resultsFile, 'w') as f:
        f.write(text)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, q in zip(axes, ['z0', 'd0', 'theta']):
        i = quantities.index(q)
        for label, r in res.items():
            if np.all(np.isnan(r[:, i])):
                continue
            ax.plot(energies, [q68(r[ok & (energy == e), i]) for e in energies], 'o-', label=label)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('E [GeV]')
        ax.set_ylabel(f'q68 of {q} [{units[i]}]')
    axes[0].legend(fontsize=8)
    fig.suptitle(f'{config}: photons from the origin, direction without the origin constraint')
    fig.tight_layout()
    fig.savefig(f'{plotDir}/origin_pointing.pdf')
    plt.close(fig)
    print('results in', resultsFile)


if __name__ == '__main__':
    main()
