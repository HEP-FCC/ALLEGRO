#!/usr/bin/env python
# coding: utf-8

# Summary plots of the photon direction without the origin constraint, on the
# discrete-energy samples with the vertex at the origin: q68 of theta, phi,
# z0 and d0 vs energy for the main approaches, from the tables written by
# direction-origin-test.py. For theta and phi the resolution WITH the origin
# constraint (cluster position after the final S-curve NN correction,
# angular_resolution_<config>[_phi]_recentered_theta_layers.json) is shown
# as reference.
# Output: plots/<config>/direction/summary_<quantity>.pdf/.png and
# summary_all.pdf/.png.

import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker

from scurve_common import setting

#-----------------
# overall settings
#-----------------
config = setting('config', 'LArPb')
originTable = f'results/direction_origin_{config}.txt'
referenceFiles = setting('referenceFiles', {'theta': f'results/angular_resolution_{config}_recentered_theta_layers.json',
                                            'phi': f'results/angular_resolution_{config}_phi_recentered_theta_layers.json'})
plotDir = f'plots/{config}/direction/'
# label in the table: (legend label, colour, marker, line style)
approaches = setting('approaches', {
    'line fit (cluster cells)': ('line fit of layer barycentres', '#7a7974', 's', '-'),
    'MLP+nu surface2 zrefl (cluster cells)': ('MLP on layer barycentres (+ per-layer $\\nu$)', '#eb6834', '^', '-'),
    'transformer surface2 zrefl (all cells)': ('transformer on cells', '#2a78d6', 'o', '-'),
    'transformer mix zrefl (all cells)': ('transformer on cells, trained with quasi-projective prior', '#1baf7a', 'o', '--'),
})
referenceStyle = ('origin constraint: cluster position + S-curve NN', 'black', 'D', ':')
quantities = {'theta': ('$\\theta$', 'mrad'), 'phi': ('$\\phi$', 'mrad'),
              'z0': ('$z_0$', 'mm'), 'd0': ('$d_0$', 'mm')}


def read_tables(filename):
    """{quantity: [energies, {label: (median, q68)}]} from the per-energy tables
    (the label ends where the numbers start)."""
    out, current = {}, None
    for line in open(filename):
        line = line.rstrip()
        head = line.split(' [')[0]
        if 'vs E [GeV]' in line and head in quantities:
            current = head
            out[current] = [None, {}]
            continue
        if current is None:
            continue
        if not line:
            current = None
            continue
        if out[current][0] is None:
            out[current][0] = np.array(line.split(), float)
            continue
        parts = line.replace('/', ' ').split()
        nE = len(out[current][0])
        label = ' '.join(parts[:-2*nE])
        v = np.array(parts[-2*nE:], float).reshape(-1, 2)
        out[current][1][label] = (v[:, 0], v[:, 1])
    return out


def draw_bias(ax, x, rows, unit, reference=None):
    """Median of truth - reco for the approaches, linear y; the range is set
    by the networks, approaches outside it (line fit) are clipped and their
    range is written in the panel."""
    limit = 0.
    for label, (legend, colour, marker, style) in approaches.items():
        if label not in rows:
            continue
        ax.plot(x, rows[label][0], marker=marker, ls=style, color=colour, lw=2, ms=6,
                mfc='white' if style == '--' else colour, label=legend)
        if not label.startswith('line fit'):
            limit = max(limit, np.max(np.abs(rows[label][0])))
    if reference is not None:
        legend, colour, marker, style = referenceStyle
        ax.plot(*reference, marker=marker, ls=style, color=colour, lw=1.5, ms=5, label=legend)
    limit = 1.35*limit
    ax.set_ylim(-limit, limit)
    for label, (legend, *_) in approaches.items():
        if label in rows and np.max(np.abs(rows[label][0])) > limit:
            v = rows[label][0]
            ax.text(0.03, 0.04, f'{legend}: {v.min():+.0f}..{v.max():+.0f} {unit} (off scale)',
                    transform=ax.transAxes, fontsize=7.5, color=approaches[label][1])
    ax.axhline(0, color='#9a9994', lw=0.8)
    ax.set_xscale('log')
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100])
    ax.set_xticklabels(['0.5', '1', '2', '5', '10', '20', '50', '100'])
    ax.grid(True, color='#e0dfd9', lw=0.6)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)


def bias_figure(tables, referenceBias):
    """Median bias vs energy of theta, phi, z0 and d0: summary_bias.pdf/.png."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for ax, q in zip(axes.flat, quantities):
        energies, rows = tables[q]
        name, unit = quantities[q]
        draw_bias(ax, energies, rows, unit, referenceBias.get(q))
        ax.set_xlabel('E [GeV]')
        ax.set_ylabel(f'median of {name} (truth $-$ reco) [{unit}]')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=9, frameon=False)
    fig.suptitle(f'{config}: photons from the origin, bias of the direction reconstructed '
                 'without the origin constraint', fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    for ext in ['pdf', 'png']:
        fig.savefig(f'{plotDir}/summary_bias.{ext}', dpi=150)
    plt.close(fig)


def draw(ax, q, tables, references):
    energies, rows = tables[q]
    for label, (legend, colour, marker, style) in approaches.items():
        if label not in rows:
            print(f'{label} not in the {q} table, skipped')
            continue
        ax.plot(energies, rows[label][1], marker=marker, ls=style, color=colour, lw=2, ms=6,
                mfc='white' if style == '--' else colour, label=legend)
    if q in references:
        e, r = references[q]
        legend, colour, marker, style = referenceStyle
        ax.plot(e, r, marker=marker, ls=style, color=colour, lw=1.5, ms=5, label=legend)
    name, unit = quantities[q]
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('E [GeV]')
    ax.set_ylabel(f'q68 of {name} [{unit}]')
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100])
    ax.set_xticklabels(['0.5', '1', '2', '5', '10', '20', '50', '100'])
    ax.yaxis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.grid(True, which='major', color='#e0dfd9', lw=0.6)
    ax.grid(True, which='minor', color='#efeee9', lw=0.4)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)


def main():
    tables = read_tables(originTable)
    references, referenceBias = {}, {}
    for q, f in referenceFiles.items():
        d = json.load(open(f))
        references[q] = (np.array(d['energies']), np.array(d['methods']['Neural network']['resolutions_q68']))
        referenceBias[q] = (np.array(d['energies']), np.array(d['methods']['Neural network']['bias_median']))
    bias_figure(tables, referenceBias)
    title = f'{config}: photons from the origin, direction reconstructed without the origin constraint'
    for q in quantities:
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        draw(ax, q, tables, references)
        ax.legend(fontsize=7.5, frameon=False)
        ax.set_title(f'{config}, photons from the origin', fontsize=10)
        fig.tight_layout()
        for ext in ['pdf', 'png']:
            fig.savefig(f'{plotDir}/summary_{q}.{ext}', dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for ax, q in zip(axes.flat, quantities):
        draw(ax, q, tables, references)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    for ext in ['pdf', 'png']:
        fig.savefig(f'{plotDir}/summary_all.{ext}', dpi=150)
    plt.close(fig)

    # numbers for the slides
    energies = tables['theta'][0]
    for q, (name, unit) in quantities.items():
        print(f'\nq68 of {q} [{unit}] vs E [GeV]')
        print(f'{"":>60s}' + ''.join(f'{e:>8g}' for e in energies))
        for label, (legend, *_) in approaches.items():
            print(f'{legend:>60s}' + ''.join(f'{v:8.2f}' for v in tables[q][1][label][1]))
        if q in references:
            e, r = references[q]
            print(f'{referenceStyle[0]:>60s}' + ''.join(
                f'{r[list(e).index(x)]:8.3f}' if x in e else f'{"":>8s}' for x in energies))
    print('plots in', plotDir)


if __name__ == '__main__':
    main()
