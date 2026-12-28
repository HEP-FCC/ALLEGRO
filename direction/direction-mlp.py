#!/usr/bin/env python
# coding: utf-8

# Regression of the photon direction from the per-layer barycentres:
#  - baseline: weighted straight-line fit of the per-layer barycentres
#    (direction_common.line_fit);
#  - MLP on the per-layer features (energy fraction, barycentre and rms in Y
#    and Z of each layer, in the local frame of the cluster), the cluster
#    quantities and the line-fit result, trained to predict the correction to
#    the line fit (targets scaled by the 16-84% half width of truth - fit).
# Targets and frame: see direction_common.py. Split 80/10/10 (train/val/test)
# with randomSeed. Results on the test events: tables in
# results/direction_mlp_<config>_<sample><runTag>.txt, plots in
# plots/<config>/direction/.

import os
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scurve_common import nLayers, setting
from direction_common import (load, cluster_frame, targets, layer_features, line_fit,
                              make_inputs, build_model, angle_residuals, q68, energy_bins,
                              summary_table, targetNames, targetUnits, reflection_signs,
                              targetReflectionSigns, symmetric_standardisation)

#-----------------
# overall settings
#-----------------
config = setting('config', 'LArPb')
sample = setting('sample', 'mix')
runTag = setting('runTag', '_nu')
cellTag = setting('cellTag', '_clustercells')  # '' = all ECAL barrel cells in the window, '_clustercells' = cells of the leading cluster
layerNu = setting('layerNu', True)  # add sin/cos(2 pi nu) of the per-layer barycentres (per-layer S-curves)
augmentZReflection = setting('augmentZReflection', False)  # reflect z -> -z half of the training events in each batch (runTag e.g. '_nu_zrefl')
# input files ('source', see direction-data.py) used for training and validation,
# None = all; the test uses all of them (e.g. (0,) = surface2 only, runTag '_surface2')
trainSources = setting('trainSources', None)
# only compute the features (featureCache, also read by direction-transformer.py) and stop, without training
featuresOnly = setting('featuresOnly', False)
dataFile = f'data/direction/{config}_{sample}{cellTag}.npz'
featureCache = f'data/direction/{config}_{sample}{cellTag}_layers{"_nu" if layerNu else ""}.npz'
modelFile = f'models/direction_mlp_{config}_{sample}{cellTag}{runTag}.pt'
resultsFile = f'results/direction_mlp_{config}_{sample}{cellTag}{runTag}.txt'
plotDir = f'plots/{config}/direction/'
randomSeed = setting('randomSeed', 42)
fractions = (0.8, 0.1, 0.1)
hidden = setting('hidden', [256, 256, 256])
dropout = setting('dropout', 0.0)
batchSize = setting('batchSize', 4096)
learningRate = setting('learningRate', 1e-3)
weightDecay = setting('weightDecay', 1e-5)
nEpochs = setting('nEpochs', 400)
patience = setting('patience', 10)
# early stopping: stop when the best validation loss has not improved by more
# than minRelImprovement (relative) for patience epochs
minRelImprovement = 1e-3
schedulerPatience = 2   # epochs without improvement before the learning rate is reduced
huberDelta = 1.0     # in units of the target scale (q68 of truth - line fit)
# central region of the generated angles, to quote results away from the edges
# of the prior (generation: |lambda| < 65 deg, |alpha| < 0.5 rad)
centralLambda = np.radians(55.)
centralAlpha = 0.4


def features():
    if os.path.exists(featureCache):
        with np.load(featureCache) as f:
            return {k: f[k] for k in f.files}
    t0 = time.time()
    d = load(dataFile)
    print(f'read {dataFile} in {time.time() - t0:.0f} s')
    lf = layer_features(d)
    fit = line_fit(lf)
    phi, rho, cot = cluster_frame(d)
    out = dict(X=make_inputs(d, lf, fit, layerNu), fit=fit, y=targets(d), cot=cot,
               energy=d['truth_e'], ecl=d['cluster_e'], ok=np.isfinite(d['cluster_e']),
               f=lf['f'], source=d.get('source', np.zeros(len(fit), np.int8)))
    np.savez(featureCache, **out)
    print(f'features computed and saved in {featureCache} in {time.time() - t0:.0f} s')
    return out


def predict(model, X, device):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 65536):
            out.append(model(torch.from_numpy(X[i:i + 65536]).to(device)).cpu().numpy())
    return np.concatenate(out)


def plot_resolution(results, energy, sel, title, filename):
    edges = energy_bins()
    centres = np.sqrt(edges[:-1]*edges[1:])
    fig, axes = plt.subplots(2, 4, figsize=(15, 6), sharex=True,
                             gridspec_kw={'height_ratios': [2, 1]})
    for i, (name, unit) in enumerate(zip(targetNames, targetUnits)):
        for label, res in results.items():
            q = [q68(res[sel & (energy >= lo) & (energy < hi), i]) for lo, hi in zip(edges[:-1], edges[1:])]
            m = [np.median(res[sel & (energy >= lo) & (energy < hi), i]) for lo, hi in zip(edges[:-1], edges[1:])]
            axes[0, i].plot(centres, q, 'o-', label=label)
            axes[1, i].plot(centres, m, 'o-')
        axes[0, i].set_xscale('log')
        axes[0, i].set_yscale('log')
        axes[0, i].set_title(f'{name}')
        axes[0, i].set_ylabel(f'q68 [{unit}]')
        axes[1, i].set_ylabel(f'median [{unit}]')
        axes[1, i].axhline(0, color='grey', lw=0.5)
        axes[1, i].set_xlabel('E [GeV]')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(filename)
    plt.close(fig)


def main():
    if featuresOnly:
        features()
        return
    os.makedirs(plotDir, exist_ok=True)
    os.makedirs(os.path.dirname(modelFile), exist_ok=True)
    os.makedirs(os.path.dirname(resultsFile), exist_ok=True)
    data = features()
    ok = data['ok']
    X, fit, y, cot, energy = data['X'], data['fit'], data['y'], data['cot'], data['energy']
    n = len(X)
    rng = np.random.default_rng(randomSeed)
    split = rng.random(n)
    train = ok & (split < fractions[0])
    val = ok & (split >= fractions[0]) & (split < fractions[0] + fractions[1])
    test = ok & (split >= fractions[0] + fractions[1])
    if trainSources is not None:
        inSources = np.isin(data['source'], trainSources)
        train &= inSources
        val &= inSources
    print(f'{n} events: train {train.sum()}, val {val.sum()}, test {test.sum()}, no cluster {(~ok).sum()}')

    # inputs z-scored on the training set, targets = (truth - fit)/scale
    if augmentZReflection:
        mean, std = symmetric_standardisation(X[train], reflection_signs(layerNu))
    else:
        mean, std = X[train].mean(axis=0), X[train].std(axis=0) + 1e-6
    Xs = ((X - mean)/std).astype(np.float32)
    delta = y - fit
    scale = np.array([q68(delta[train, i]) for i in range(4)])
    T = (delta/scale).astype(np.float32)
    print('target scales (q68 of truth - line fit):', scale)

    torch.manual_seed(randomSeed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(X.shape[1], 4, hidden, dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learningRate, weight_decay=weightDecay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.3, patience=schedulerPatience, min_lr=1e-6)
    lossFn = nn.HuberLoss(delta=huberDelta)
    Xtr = torch.from_numpy(Xs[train]).to(device)
    Ttr = torch.from_numpy(T[train]).to(device)
    Xva = torch.from_numpy(Xs[val]).to(device)
    Tva = torch.from_numpy(T[val]).to(device)
    xSigns = torch.from_numpy(reflection_signs(layerNu)).to(device)
    tSigns = torch.from_numpy(targetReflectionSigns).to(device)
    best, bestState, wait, history = np.inf, None, 0, []
    for epoch in range(nEpochs):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(Xtr), device=device)
        total = 0.
        for i in range(0, len(perm), batchSize):
            idx = perm[i:i + batchSize]
            xb, tb = Xtr[idx], Ttr[idx]
            if augmentZReflection:
                flip = (torch.rand(len(idx), 1, device=device) < 0.5)
                xb = torch.where(flip, xb*xSigns, xb)
                tb = torch.where(flip, tb*tSigns, tb)
            loss = lossFn(model(xb), tb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()*len(idx)
        model.eval()
        with torch.no_grad():
            vloss = sum(lossFn(model(Xva[i:i + 65536]), Tva[i:i + 65536]).item()*len(Xva[i:i + 65536])
                        for i in range(0, len(Xva), 65536))/len(Xva)
        scheduler.step(vloss)
        history.append((total/len(Xtr), vloss))
        print(f'epoch {epoch:3d}: train {total/len(Xtr):.5f} val {vloss:.5f} '
              f'lr {optimizer.param_groups[0]["lr"]:.1e} ({time.time() - t0:.0f} s)', flush=True)
        if vloss < best*(1 - minRelImprovement):
            best, wait = vloss, 0
            bestState = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(bestState)
    torch.save({'state_dict': bestState, 'hidden': hidden, 'dropout': dropout, 'layerNu': layerNu, 'augmentZReflection': augmentZReflection, 'mean': mean,
                'std': std, 'scale': scale, 'history': history}, modelFile)

    pred = fit + predict(model, Xs, device)*scale
    lam = np.arctan(y[:, 3] + cot)
    alpha = np.arctan(y[:, 2])
    central = (np.abs(lam) < centralLambda) & (np.abs(alpha) < centralAlpha)
    results = {'line fit': angle_residuals(fit, y, cot), 'MLP': angle_residuals(pred, y, cot)}
    with open(resultsFile, 'w') as f:
        regions = [('all test events', test), ('central angles', test & central)]
        if 'source' in data and data['source'].max() > 0:
            regions += [(f'input file {k}', test & (data['source'] == k)) for k in np.unique(data['source'])]
        for region, sel in regions:
            for label, res in results.items():
                summary_table(res[sel], energy[sel], f'{label}, {region}', f)
    for region, sel, suffix in [('all test events', test, ''), ('central angles', test & central, '_central')]:
        plot_resolution(results, energy, sel, f'{config} {sample}: {region}',
                        f'{plotDir}/resolution_mlp{cellTag}{runTag}{suffix}.pdf')

    fig, ax = plt.subplots()
    h = np.array(history)
    ax.plot(h[:, 0], label='train')
    ax.plot(h[:, 1], label='val')
    ax.set_xlabel('epoch')
    ax.set_ylabel('Huber loss')
    ax.legend()
    fig.savefig(f'{plotDir}/loss_mlp{cellTag}{runTag}.pdf')
    plt.close(fig)
    print('results in', resultsFile, 'plots in', plotDir)


if __name__ == '__main__':
    main()
