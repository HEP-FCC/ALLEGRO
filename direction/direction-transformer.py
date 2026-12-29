#!/usr/bin/env python
# coding: utf-8

# Regression of the photon direction from the cells: transformer encoder on
# the cells of the event seen as a set of points (no fixed grid, so strips,
# inclined modules and projective cells need no special treatment).
#  - tokens: the nCells most energetic cells in the window of the leading
#    cluster (direction-data.py), features: position in the local frame of the
#    cluster (X - rRef, Y, dZ w.r.t. the projective line of the cluster),
#    log(E_cell/E_cl), E_cell/E_cl, plus a learned embedding of the layer;
#  - one global token from the cluster quantities and the line-fit result
#    (the same as the MLP), whose output gives the prediction;
#  - target: correction to the line fit, scaled as in direction-mlp.py.
# Same split, targets and evaluation as direction-mlp.py, whose feature cache
# (data/direction/<config>_<sample>_layers[_nu].npz) must exist.

import os
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scurve_common import nLayers, setting
from direction_common import (load, cluster_frame, rRef, angle_residuals, q68,
                              summary_table, reflection_signs, targetReflectionSigns,
                              symmetric_standardisation)

#-----------------
# overall settings
#-----------------
config = setting('config', 'LArPb')
sample = setting('sample', 'mix')
runTag = setting('runTag', '')
layerNu = setting('layerNu', False)  # per-layer position in the theta cell in the global token (see direction-mlp.py)
augmentZReflection = setting('augmentZReflection', False)  # reflect z -> -z half of the training events in each batch (runTag e.g. '_zrefl')
# input files ('source', see direction-data.py) used for training and validation,
# None = all; the test uses all of them (e.g. (0,) = surface2 only, runTag '_surface2')
trainSources = setting('trainSources', None)
dataFile = f'data/direction/{config}_{sample}.npz'
featureCache = f'data/direction/{config}_{sample}_layers{"_nu" if layerNu else ""}.npz'
nCells = setting('nCells', 384)
cellCache = f'data/direction/{config}_{sample}_cells{nCells}.npz'
# only compute the cell tokens (cellCache) and stop, without training (no GPU needed)
cellsOnly = setting('cellsOnly', False)
modelFile = f'models/direction_transformer_{config}_{sample}{runTag}.pt'
resultsFile = f'results/direction_transformer_{config}_{sample}{runTag}.txt'
plotDir = f'plots/{config}/direction/'
randomSeed = setting('randomSeed', 42)
fractions = (0.8, 0.1, 0.1)
dModel = setting('dModel', 128)
nHeads = setting('nHeads', 8)
nBlocks = setting('nBlocks', 6)
dFeedForward = setting('dFeedForward', 512)
dropout = setting('dropout', 0.0)
batchSize = setting('batchSize', 512)
learningRate = setting('learningRate', 3e-4)
weightDecay = setting('weightDecay', 1e-4)
nEpochs = setting('nEpochs', 20)
warmupSteps = setting('warmupSteps', 1000)
huberDelta = 1.0
maxTrainEvents = setting('maxTrainEvents', None)  # None = all, else a subset of the training events (learning curves)
centralLambda = np.radians(55.)
centralAlpha = 0.4
positionScale = 50.     # mm
nCellFeatures = 6


def cell_tokens():
    """(N, nCells, nCellFeatures) float16 features and (N, nCells) int8 layer
    (-1 = padding) of the nCells most energetic cells of each event."""
    if os.path.exists(cellCache):
        with np.load(cellCache) as f:
            return f['feat'], f['layer']
    t0 = time.time()
    feat, layer = make_cell_tokens(load(dataFile))
    np.savez(cellCache, feat=feat, layer=layer)
    print(f'cell tokens computed and saved in {cellCache} in {time.time() - t0:.0f} s')
    return feat, layer


def make_cell_tokens(d):
    """Cell tokens (see cell_tokens) of a dataset of direction-data.py."""
    n = len(d['cluster_e'])
    off = d['offsets']
    ncell = np.diff(off)
    evt = np.repeat(np.arange(n), ncell)
    e = d['cell_e']
    order = np.lexsort((-e, evt))
    rank = np.arange(len(e)) - off[evt[order]]
    keep = order[rank < nCells]
    slot = rank[rank < nCells]
    ev = evt[keep]
    phi, rho, cot = cluster_frame(d)
    c, s = np.cos(phi)[ev], np.sin(phi)[ev]
    x, y, z = d['cell_x'][keep], d['cell_y'][keep], d['cell_z'][keep]
    X = x*c + y*s
    Y = -x*s + y*c
    dZ = z - X*cot[ev]
    frac = e[keep]/d['cluster_e'][ev]
    feat = np.zeros((n, nCells, nCellFeatures), dtype=np.float16)
    layer = np.full((n, nCells), -1, dtype=np.int8)
    feat[ev, slot] = np.stack([(X - rRef)/(2*positionScale), Y/positionScale, dZ/positionScale,
                               np.log(np.maximum(frac, 1e-6)), 10*frac,
                               np.ones_like(frac)], axis=1).astype(np.float16)
    layer[ev, slot] = d['cell_layer'][keep]
    return feat, layer


class DirectionTransformer(nn.Module):
    def __init__(self, nGlobal, nout):
        super().__init__()
        self.cellEmbed = nn.Sequential(nn.Linear(nCellFeatures, dModel), nn.SiLU(), nn.Linear(dModel, dModel))
        self.layerEmbed = nn.Embedding(nLayers, dModel)
        self.globalEmbed = nn.Sequential(nn.Linear(nGlobal, dModel), nn.SiLU(), nn.Linear(dModel, dModel))
        block = nn.TransformerEncoderLayer(dModel, nHeads, dFeedForward, dropout,
                                           activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, nBlocks, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(dModel), nn.Linear(dModel, dModel), nn.SiLU(),
                                  nn.Linear(dModel, nout))

    def forward(self, feat, layer, glob):
        pad = layer < 0
        tokens = self.cellEmbed(feat) + self.layerEmbed(layer.clamp(min=0).long())
        tokens = torch.cat([self.globalEmbed(glob)[:, None], tokens], dim=1)
        mask = torch.cat([torch.zeros_like(pad[:, :1]), pad], dim=1)
        out = self.encoder(tokens, src_key_padding_mask=mask)
        return self.head(out[:, 0])


def main():
    if cellsOnly:
        cell_tokens()
        return
    os.makedirs(plotDir, exist_ok=True)
    with np.load(featureCache) as f:
        data = {k: f[k] for k in f.files}
    feat, layer = cell_tokens()
    ok, fit, y, cot, energy = data['ok'], data['fit'], data['y'], data['cot'], data['energy']
    # global inputs: the MLP inputs after the per-layer barycentres and widths,
    # i.e. per-layer nu (if layerNu), the cluster features and the line fit
    G = data['X'][:, 5*nLayers:]
    n = len(G)
    rng = np.random.default_rng(randomSeed)
    split = rng.random(n)
    train = ok & (split < fractions[0])
    val = ok & (split >= fractions[0]) & (split < fractions[0] + fractions[1])
    test = ok & (split >= fractions[0] + fractions[1])
    if trainSources is not None:
        inSources = np.isin(data['source'], trainSources)
        train &= inSources
        val &= inSources
    trainIdx = np.flatnonzero(train)
    if maxTrainEvents is not None:
        trainIdx = trainIdx[:maxTrainEvents]
    gSigns = reflection_signs(layerNu)[5*nLayers:]
    if augmentZReflection:
        gmean, gstd = symmetric_standardisation(G[train], gSigns)
    else:
        gmean, gstd = G[train].mean(axis=0), G[train].std(axis=0) + 1e-6
    Gs = ((G - gmean)/gstd).astype(np.float32)
    delta = y - fit
    scale = np.array([q68(delta[train, i]) for i in range(4)])
    T = (delta/scale).astype(np.float32)
    print(f'train {len(trainIdx)}, val {val.sum()}, test {test.sum()}; target scales {scale}')

    torch.manual_seed(randomSeed)
    device = torch.device('cuda')
    featGPU = torch.from_numpy(feat).to(device)
    layerGPU = torch.from_numpy(layer).to(device)
    GGPU = torch.from_numpy(Gs).to(device)
    TGPU = torch.from_numpy(T).to(device)
    # z -> -z: cell feature dZ (index 2), global inputs and targets change sign
    featSigns = torch.ones(nCellFeatures, device=device, dtype=torch.float16)
    featSigns[2] = -1
    gSignsGPU = torch.from_numpy(gSigns).to(device)
    tSignsGPU = torch.from_numpy(targetReflectionSigns).to(device)
    model = DirectionTransformer(G.shape[1], 4).to(device)
    print(f'{sum(p.numel() for p in model.parameters())} parameters')
    optimizer = torch.optim.AdamW(model.parameters(), lr=learningRate, weight_decay=weightDecay)
    stepsPerEpoch = int(np.ceil(len(trainIdx)/batchSize))
    totalSteps = nEpochs*stepsPerEpoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1., (step + 1)/warmupSteps)*0.5*(1 + np.cos(np.pi*min(step, totalSteps)/totalSteps)))
    scaler = torch.cuda.amp.GradScaler()
    lossFn = nn.HuberLoss(delta=huberDelta)

    def run(idx, chunk=2048):
        model.eval()
        out = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for i in range(0, len(idx), chunk):
                j = torch.from_numpy(idx[i:i + chunk]).to(device)
                out.append(model(featGPU[j], layerGPU[j], GGPU[j]).float())
        return torch.cat(out)

    valIdx = np.flatnonzero(val)
    trainIdxGPU = torch.from_numpy(trainIdx).to(device)
    best, bestState, history = np.inf, None, []
    for epoch in range(nEpochs):
        t0 = time.time()
        model.train()
        perm = trainIdxGPU[torch.randperm(len(trainIdxGPU), device=device)]
        total = 0.
        for i in range(0, len(perm), batchSize):
            j = perm[i:i + batchSize]
            fb, gb, tb = featGPU[j], GGPU[j], TGPU[j]
            if augmentZReflection:
                flip = torch.rand(len(j), 1, device=device) < 0.5
                fb = torch.where(flip[:, :, None], fb*featSigns, fb)
                gb = torch.where(flip, gb*gSignsGPU, gb)
                tb = torch.where(flip, tb*tSignsGPU, tb)
            with torch.autocast('cuda', dtype=torch.float16):
                loss = lossFn(model(fb, layerGPU[j], gb).float(), tb)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()*len(j)
        vloss = lossFn(run(valIdx), TGPU[torch.from_numpy(valIdx).to(device)]).item()
        history.append((total/len(perm), vloss))
        print(f'epoch {epoch:3d}: train {total/len(perm):.5f} val {vloss:.5f} '
              f'lr {optimizer.param_groups[0]["lr"]:.1e} ({time.time() - t0:.0f} s)', flush=True)
        if vloss < best:
            best = vloss
            bestState = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(bestState)
    torch.save({'state_dict': bestState, 'layerNu': layerNu, 'augmentZReflection': augmentZReflection, 'gmean': gmean, 'gstd': gstd, 'scale': scale,
                'history': history, 'nCells': nCells, 'dModel': dModel, 'nHeads': nHeads,
                'nBlocks': nBlocks, 'dFeedForward': dFeedForward}, modelFile)

    testIdx = np.flatnonzero(test)
    pred = fit[testIdx] + run(testIdx).cpu().numpy()*scale
    yt, cott, et = y[testIdx], cot[testIdx], energy[testIdx]
    lam = np.arctan(yt[:, 3] + cott)
    alpha = np.arctan(yt[:, 2])
    central = (np.abs(lam) < centralLambda) & (np.abs(alpha) < centralAlpha)
    results = {'line fit': angle_residuals(fit[testIdx], yt, cott),
               'transformer': angle_residuals(pred, yt, cott)}
    with open(resultsFile, 'w') as f:
        regions = [('all test events', np.ones(len(testIdx), bool)), ('central angles', central)]
        if 'source' in data and data['source'].max() > 0:
            regions += [(f'input file {k}', data['source'][testIdx] == k) for k in np.unique(data['source'])]
        for region, sel in regions:
            for label, res in results.items():
                summary_table(res[sel], et[sel], f'{label}, {region}', f)
    np.savez(resultsFile.replace('.txt', '_pred.npz'), testIdx=testIdx, pred=pred)

    fig, ax = plt.subplots()
    h = np.array(history)
    ax.plot(h[:, 0], label='train')
    ax.plot(h[:, 1], label='val')
    ax.set_xlabel('epoch')
    ax.set_ylabel('Huber loss')
    ax.legend()
    fig.savefig(f'{plotDir}/loss_transformer{runTag}.pdf')
    plt.close(fig)
    print('results in', resultsFile)


if __name__ == '__main__':
    main()
