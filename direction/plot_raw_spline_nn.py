#!/usr/bin/env python
# coding: utf-8

# Raw / 2D spline / NN comparison in cluster-energy bins, in the ALLEGRO
# style (ALLEGRO/plot_style, used from PYTHONPATH or from ../plot_style):
# the same content as the
# comparison_raw_spline_nn_E_<emin>-<emax>.pdf of s-shape-correction-2d.py,
# one figure per panel (residual distributions, mean residual vs nu).
# Input: the test residuals of the continuous sample written by
# s-shape-correction-2d.py (doTraining = True) in
# results/raw_spline_nn_test_<config>[_phi][_<runTag>].npz.

import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
try:
    from allegro_style import mpl as amp
except ImportError:   # ALLEGRO/plot_style, next to this folder
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plot_style'))
    from allegro_style import mpl as amp

# (key in the npz, legend, style colour number, style line style number):
# colour 2 (yellow) is too pale for lines; line styles 0 solid, 1 dashed,
# 3 dash-dot (2, dotted, is too faint)
methods = [('raw', 'Uncorrected', 0, 3), ('spline2D', '2D spline', 1, 1),
           ('nn', 'Neural network', 3, 0)]


def gauss(x, n, mu, sigma):
    return n*np.exp(-0.5*((x - mu)/sigma)**2)


def core_sigma(v):
    """Gaussian fit of the core, in +-3 robust sigma (IQR/1.349) with 50
    bins, as in s-shape-correction-2d.py."""
    robust = (np.percentile(v, 75) - np.percentile(v, 25))/1.349
    counts, edges = np.histogram(v, bins=50, range=(-3*robust, 3*robust))
    x = 0.5*(edges[:-1] + edges[1:])
    ok = counts > 0
    p, cov = curve_fit(gauss, x[ok], counts[ok], p0=(counts.max(), 0., robust),
                       sigma=np.sqrt(counts[ok]), absolute_sigma=True)
    return abs(p[2]), np.sqrt(cov[2, 2])


def plot_bin(d, emin, emax, args):
    """Residual and profile figures for the clusters with emin <= E_cl < emax."""
    mask = (d['e_cl'] >= emin) & (d['e_cl'] < emax)
    if mask.sum() < 500:
        print(f'E = {emin:g}-{emax:g} GeV: only {mask.sum()} events, skipped')
        return
    nu = d['nu'][mask]
    phi = str(d['correctionTarget']) == 'phi'
    angle = r'\phi' if phi else r'\theta'
    cell = r'\Delta\phi_{cell}' if phi else r'\Delta\theta_{cell}'
    info = f'{args.info}\n{args.label}, {emin:g} < $E_{{cl}}$ < {emax:g} GeV'
    tag = f'{args.output}_E_{emin:.1f}-{emax:.1f}'

    # residual distributions
    fig, ax = plt.subplots()
    edges = np.linspace(-args.range, args.range, 61)
    top = 0.
    for key, name, i, style in methods:
        v = d[key][mask]
        sigma, _ = core_sigma(v)
        counts, _ = np.histogram(v, bins=edges, density=True)
        top = max(top, counts.max())
        ax.stairs(counts, edges, label=f'{name}, $\\sigma$ = {sigma:.4f}', **amp.line(i, linestyle=style))
        print(f'{args.label} {emin:g}-{emax:g} GeV {name}: core sigma {sigma:.5f} cells = '
              f'{sigma*float(d["residualUnit"])*1e3:.4f} mrad ({mask.sum()} events)')
    ax.set_xlim(-args.range, args.range)
    ax.set_ylim(0, 1.5*top)
    ax.set_xlabel(f'$({angle}_{{cl}} - {angle}_{{true}})/{cell}$')
    ax.set_ylabel('Normalised entries')
    amp.label(ax)
    amp.info(ax, process=info)
    amp.legend(ax, x=0.52, align='left')
    out = os.path.join(args.outdir, f'{tag}_residual.pdf')
    fig.savefig(out)
    plt.close(fig)
    print('Saved', out)

    # mean residual vs nu (the S-curve)
    fig, ax = plt.subplots()
    nuEdges = np.linspace(-0.5, 0.5, 51)
    nuCentres = 0.5*(nuEdges[:-1] + nuEdges[1:])
    entries, _ = np.histogram(nu, bins=nuEdges)
    ok = entries > 1
    bottom, top = 0., 0.
    for key, name, i, _ in methods:
        v = d[key][mask]
        s1, _ = np.histogram(nu, bins=nuEdges, weights=v)
        s2, _ = np.histogram(nu, bins=nuEdges, weights=v**2)
        mean = s1[ok]/entries[ok]
        err = np.sqrt(np.maximum(s2[ok]/entries[ok] - mean**2, 0)/entries[ok])
        ax.errorbar(nuCentres[ok], mean, yerr=err, linestyle='none', label=name, **amp.points(i))
        bottom, top = min(bottom, (mean - err).min()), max(top, (mean + err).max())
    ax.axhline(0, color='black', lw=0.5)
    span = max(abs(bottom), abs(top))
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-1.3*span, 2.0*span)
    ax.set_xlabel(r'$\nu$')
    ax.set_ylabel(f'$\\langle {angle}_{{cl}} - {angle}_{{true}} \\rangle/{cell}$')
    amp.label(ax)
    amp.info(ax, process=info)
    amp.legend(ax)
    out = os.path.join(args.outdir, f'{tag}_profile.pdf')
    fig.savefig(out)
    plt.close(fig)
    print('Saved', out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--npz', required=True)
    parser.add_argument('--label', required=True, help='detector label, e.g. LAr/Pb')
    parser.add_argument('--emin', type=float, default=22.)
    parser.add_argument('--emax', type=float, default=33.)
    parser.add_argument('--all', action='store_true',
                        help='all the bins of s-shape-correction-2d.py (0-110 GeV in steps of '
                             '11 GeV) instead of --emin/--emax')
    parser.add_argument('--range', type=float, default=0.3, help='residual histogram range [cells]')
    parser.add_argument('--info', default='Single photons, ECAL barrel')
    parser.add_argument('--outdir', default='plots/allegro_style')
    parser.add_argument('-o', '--output', required=True, help='output stem, e.g. comparison_raw_spline_nn_LArPb')
    args = parser.parse_args()

    d = np.load(args.npz)
    os.makedirs(args.outdir, exist_ok=True)
    amp.use()
    edges = np.linspace(0., 110., 11) if args.all else [args.emin, args.emax]
    for emin, emax in zip(edges[:-1], edges[1:]):
        plot_bin(d, emin, emax, args)


if __name__ == '__main__':
    main()
