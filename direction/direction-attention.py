#!/usr/bin/env python
# coding: utf-8

# What the attention heads of the direction transformer (direction-transformer.py)
# look at, on test events of the surface sample:
#  - for the cell queries, per block and head: attention to the global token,
#    to the cell itself and to cells of the same layer, attention-weighted mean
#    distance |dX|, |dY|, |dZ| to the keys and energy fraction of the keys,
#    each compared with uniform attention over the cells of the event, and
#    effective number of keys exp(entropy);
#  - for the global token (whose output gives the prediction): attention vs
#    layer and vs energy rank of the cell;
#  - ablation: output of one head set to zero, change of the Huber loss and of
#    q68 of the four (scaled) target corrections.
# The forward pass is redone by hand from the weights of nn.TransformerEncoderLayer
# (norm_first) and checked against the model.
# Output: results/direction_attention_<config>_<sample><runTag>.txt and
# plots/<config>/direction/attention<runTag>_*.pdf/.png

import importlib.util
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scurve_common import nLayers, setting
from direction_common import q68

# the transformer script of this folder (the script can run from another folder, where its outputs are written)
spec = importlib.util.spec_from_file_location('dt', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'direction-transformer.py'))
dt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dt)

#-----------------
# overall settings
#-----------------
config = setting('config', 'LArPb')
sample = setting('sample', 'mix')
runTag = setting('runTag', '_surface2_zrefl')
source = setting('source', 0)  # test events of this input file (0 = surface2)
energyRanges = setting('energyRanges', [(0.5, 2.), (5., 20.), (50., 100.)])
nEvents = setting('nEvents', 8000)  # per energy range
chunk = 64
modelFile = f'models/direction_transformer_{config}_{sample}{runTag}.pt'
resultsFile = f'results/direction_attention_{config}_{sample}{runTag}.txt'
plotDir = f'plots/{config}/direction/'
cellMetrics = ['global', 'self', 'same layer', '|dX| ratio', '|dY| ratio', '|dZ| ratio',
               'key frac ratio', 'n eff']


def encode(model, feat, layer, glob, ablate=None, keepAttention=False):
    """Prediction (and the attention of every block, (N, heads, T, T)) with the
    output of head ablate = (block, head) set to zero."""
    pad = layer < 0
    x = model.cellEmbed(feat) + model.layerEmbed(layer.clamp(min=0).long())
    x = torch.cat([model.globalEmbed(glob)[:, None], x], dim=1)
    mask = torch.cat([torch.zeros_like(pad[:, :1]), pad], dim=1)
    n, t, d = x.shape
    h = dt.nHeads
    attention = []
    for b, block in enumerate(model.encoder.layers):
        sa = block.self_attn
        q, k, v = F.linear(block.norm1(x), sa.in_proj_weight, sa.in_proj_bias).chunk(3, dim=-1)
        q, k, v = [z.view(n, t, h, d//h).transpose(1, 2) for z in (q, k, v)]
        s = q @ k.transpose(-1, -2)/np.sqrt(d//h)
        a = torch.softmax(s.masked_fill(mask[:, None, None, :], -np.inf), dim=-1)
        o = a @ v
        if ablate is not None and ablate[0] == b:
            o[:, ablate[1]] = 0
        x = x + sa.out_proj(o.transpose(1, 2).reshape(n, t, d))
        x = x + block.linear2(block.activation(block.linear1(block.norm2(x))))
        if keepAttention:
            attention.append(a)
    return model.head(x[:, 0]), attention


def cell_statistics(attention, feat, layer):
    """Per block and head: sums over the cell queries of the metrics in
    cellMetrics (uniform and energy-weighted queries), and attention of the
    global token per layer and per energy rank."""
    valid = layer >= 0
    pos = torch.stack([100*feat[..., 0], 50*feat[..., 1], 50*feat[..., 2]], dim=-1).float()
    frac = 0.1*feat[..., 4].float()
    nValid = valid.sum(1, keepdim=True).float()
    vq = valid[:, :, None] & valid[:, None, :]              # query and key cells
    dist = (pos[:, :, None, :] - pos[:, None, :, :]).abs()   # (N, T, T, 3)
    uniformDist = (dist*vq[..., None]).sum(2)/nValid[..., None]
    uniformFrac = (frac*valid).sum(1, keepdim=True)/nValid
    sameLayer = (layer[:, :, None] == layer[:, None, :]) & vq
    eye = torch.eye(layer.shape[1], dtype=torch.bool, device=layer.device)
    qw = {'uniform': valid.float(), 'energy': frac*valid}
    out = {k: np.zeros((len(attention), dt.nHeads, len(cellMetrics))) for k in qw}
    gLayer = np.zeros((len(attention), dt.nHeads, nLayers))
    gRank = np.zeros((len(attention), dt.nHeads, layer.shape[1]))
    for b, a in enumerate(attention):
        a = a.float()
        ac = a[:, :, 1:, 1:]                                 # cell queries, cell keys
        m = [a[:, :, 1:, 0],
             (ac*eye).sum(-1),
             (ac*sameLayer[:, None]).sum(-1)]
        for c in range(3):
            m.append((ac*dist[None, ..., c].transpose(0, 1)).sum(-1)/(uniformDist[:, None, :, c] + 1e-6))
        m.append((ac*frac[:, None, None, :]).sum(-1)/uniformFrac[:, None])
        m.append(torch.exp(-(a[:, :, 1:]*torch.log(a[:, :, 1:] + 1e-12)).sum(-1)))
        for key, w in qw.items():
            for i, v in enumerate(m):
                out[key][b, :, i] = (v*w[:, None]).sum((0, 2)).cpu().numpy()
        g = a[:, :, 0, 1:]
        for L in range(nLayers):
            gLayer[b, :, L] = (g*(layer == L)[:, None]).sum((0, 2)).cpu().numpy()
        gRank[b] = g.sum(0).cpu().numpy()
    norm = {'uniform': valid.sum().item(), 'energy': (frac*valid).sum().item()}
    return out, norm, gLayer, gRank


def heatmap(ax, values, title, fmt='{:.2f}', cmap='viridis'):
    im = ax.imshow(values, cmap=cmap, aspect='auto')
    for (b, h), v in np.ndenumerate(values):
        ax.text(h, b, fmt.format(v), ha='center', va='center', fontsize=6.5,
                color='white' if v < 0.5*(values.max() + values.min()) else 'black')
    ax.set_xticks(range(values.shape[1]))
    ax.set_yticks(range(values.shape[0]))
    ax.set_xlabel('head')
    ax.set_ylabel('block')
    ax.set_title(title, fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.046)


def main():
    with np.load(dt.featureCache) as f:
        data = {k: f[k] for k in ['ok', 'fit', 'y', 'X', 'energy', 'source']}
    feat, layer = dt.cell_tokens()
    ck = torch.load(modelFile, map_location='cpu', weights_only=False)
    G = data['X'][:, 5*nLayers:]
    Gs = ((G - ck['gmean'])/ck['gstd']).astype(np.float32)
    T = ((data['y'] - data['fit'])/ck['scale']).astype(np.float32)
    n = len(G)
    split = np.random.default_rng(dt.randomSeed).random(n)
    test = data['ok'] & (split >= dt.fractions[0] + dt.fractions[1]) & (data['source'] == source)
    device = torch.device('cuda')
    model = dt.DirectionTransformer(G.shape[1], 4).to(device)
    model.load_state_dict(ck['state_dict'])
    model.eval()
    lossFn = nn.HuberLoss(delta=dt.huberDelta)
    rng = np.random.default_rng(1)

    report = open(resultsFile, 'w')

    def say(s=''):
        print(s)
        report.write(s + '\n')

    say(f'{modelFile}, test events of source {source}, {nEvents} per energy range')
    nB = len(model.encoder.layers)
    for lo, hi in energyRanges:
        idx = np.flatnonzero(test & (data['energy'] >= lo) & (data['energy'] < hi))
        idx = np.sort(rng.choice(idx, min(nEvents, len(idx)), replace=False))
        tag = f'E{lo:g}-{hi:g}'
        sums, norms = None, {'uniform': 0., 'energy': 0.}
        gLayer = gRank = 0
        layerCells = np.zeros(nLayers)
        layerEnergy = np.zeros(nLayers)
        preds = {None: []}
        ablations = [(b, h) for b in range(nB) for h in range(dt.nHeads)]
        for ab in ablations:
            preds[ab] = []
        with torch.no_grad():
            for i in range(0, len(idx), chunk):
                j = idx[i:i + chunk]
                fb = torch.from_numpy(feat[j]).to(device).float()
                lb = torch.from_numpy(layer[j]).to(device)
                gb = torch.from_numpy(Gs[j]).to(device)
                p, att = encode(model, fb, lb, gb, keepAttention=True)
                if i == 0:
                    ref = model(fb, lb, gb)
                    say(f'{tag}: max |manual - model| = {(p - ref).abs().max().item():.2e}')
                preds[None].append(p.cpu().numpy())
                s, nrm, gl, gr = cell_statistics(att, fb, lb)
                sums = s if sums is None else {k: sums[k] + s[k] for k in s}
                for k in nrm:
                    norms[k] += nrm[k]
                gLayer = gLayer + gl
                gRank = gRank + gr
                lc = layer[j]
                fr = 0.1*feat[j][..., 4].astype(np.float64)
                for L in range(nLayers):
                    layerCells[L] += (lc == L).sum()
                    layerEnergy[L] += fr[lc == L].sum()
                del att
                for ab in ablations:
                    preds[ab].append(encode(model, fb, lb, gb, ablate=ab)[0].cpu().numpy())
        target = torch.from_numpy(T[idx])
        loss, width = {}, {}
        for ab, v in preds.items():
            v = np.concatenate(v)
            loss[ab] = lossFn(torch.from_numpy(v), target).item()
            width[ab] = np.array([q68(T[idx, c] - v[:, c]) for c in range(4)])

        nEv = len(idx)
        say(f'\n=== {tag} GeV: {nEv} events, mean {layerCells.sum()/nEv:.0f} cell tokens; '
            f'cells per layer {np.round(layerCells/layerCells.sum(), 3)}, '
            f'energy per layer {np.round(layerEnergy/layerEnergy.sum(), 3)}')
        for key in ['uniform', 'energy']:
            v = sums[key]/norms[key]
            say(f'\ncell queries ({key}-weighted): ' + ', '.join(cellMetrics) +
                '; ratios = attention-weighted / uniform over the cells of the event')
            for b in range(nB):
                for h in range(dt.nHeads):
                    say(f'  block {b} head {h}: ' + ' '.join(f'{x:7.3f}' for x in v[b, h]))
            fig, axes = plt.subplots(2, 4, figsize=(17, 7))
            for ax, c, name in zip(axes.flat, range(len(cellMetrics)), cellMetrics):
                heatmap(ax, v[:, :, c], name, fmt='{:.1f}' if name == 'n eff' else '{:.2f}')
            fig.suptitle(f'{config}{runTag}, {tag} GeV: attention of the cell queries ({key}-weighted)')
            fig.tight_layout()
            for ext in ['pdf', 'png']:
                fig.savefig(f'{plotDir}/attention{runTag}_cells_{key}_{tag}.{ext}', dpi=130)
            plt.close(fig)

        gl = gLayer/nEv
        say('\nglobal token: attention per layer (sum over the cells of the layer), last line = energy share')
        for b in range(nB):
            for h in range(dt.nHeads):
                say(f'  block {b} head {h}: ' + ' '.join(f'{x:6.3f}' for x in gl[b, h]) +
                    f'  global/self {1 - gl[b, h].sum():.3f}')
        say('  energy share:       ' + ' '.join(f'{x:6.3f}' for x in layerEnergy/layerEnergy.sum()))
        gr = gRank/nEv
        say('global token: attention on the 1, 2-5, 6-20, 21-100, 101-384 most energetic cells')
        edges = [0, 1, 5, 20, 100, gr.shape[-1]]
        for b in range(nB):
            for h in range(dt.nHeads):
                say(f'  block {b} head {h}: ' + ' '.join(f'{gr[b, h, e0:e1].sum():6.3f}'
                                                         for e0, e1 in zip(edges[:-1], edges[1:])))

        fig, axes = plt.subplots(nB, 2, figsize=(12, 2.3*nB))
        for b in range(nB):
            ax = axes[b, 0]
            for h in range(dt.nHeads):
                ax.plot(range(nLayers), gl[b, h], marker='o', ms=3, lw=1, label=f'head {h}')
            ax.plot(range(nLayers), layerEnergy/layerEnergy.sum(), 'k--', lw=1.5, label='energy share')
            ax.set_ylabel(f'block {b}')
            ax = axes[b, 1]
            for h in range(dt.nHeads):
                ax.plot(np.arange(1, gr.shape[-1] + 1), np.cumsum(gr[b, h]), lw=1)
            ax.set_xscale('log')
        axes[-1, 0].set_xlabel('layer')
        axes[-1, 1].set_xlabel('energy rank of the cell')
        axes[0, 0].set_title('global token: attention per layer')
        axes[0, 1].set_title('global token: cumulative attention vs energy rank')
        axes[0, 0].legend(fontsize=6, ncol=3)
        fig.suptitle(f'{config}{runTag}, {tag} GeV')
        fig.tight_layout()
        for ext in ['pdf', 'png']:
            fig.savefig(f'{plotDir}/attention{runTag}_global_{tag}.{ext}', dpi=130)
        plt.close(fig)

        say(f'\nablation: Huber loss {loss[None]:.4f}, q68 of the scaled corrections '
            f'(dY, dZ, tY, dtZ) {np.round(width[None], 4)}')
        dl = np.array([[loss[(b, h)]/loss[None] - 1 for h in range(dt.nHeads)] for b in range(nB)])
        dw = np.array([[width[(b, h)]/width[None] - 1 for h in range(dt.nHeads)] for b in range(nB)])
        for b in range(nB):
            for h in range(dt.nHeads):
                say(f'  block {b} head {h}: loss {100*dl[b, h]:+6.1f}%  q68 ' +
                    ' '.join(f'{100*x:+6.1f}%' for x in dw[b, h]))
        fig, axes = plt.subplots(1, 5, figsize=(22, 4))
        heatmap(axes[0], 100*dl, 'Huber loss change [%]', fmt='{:.0f}', cmap='magma')
        for c, name in enumerate(['dY', 'dZ', 'tY', 'dtZ']):
            heatmap(axes[c + 1], 100*dw[:, :, c], f'q68 change of {name} [%]', fmt='{:.0f}', cmap='magma')
        fig.suptitle(f'{config}{runTag}, {tag} GeV: output of one head set to zero')
        fig.tight_layout()
        for ext in ['pdf', 'png']:
            fig.savefig(f'{plotDir}/attention{runTag}_ablation_{tag}.{ext}', dpi=130)
        plt.close(fig)
    report.close()


if __name__ == '__main__':
    main()
