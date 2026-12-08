#!/usr/bin/env python
# -------------------------------------------------------------------------------------------
#
# evaluate_calibration_reco.py
#
# Response and resolution of the energy of the clusters before and after the MVA calibration applied in the
# reconstruction: CalibrateCaloClusters (k4RecCalorimeter) writes the calibrated clusters in Calibrated<clusters>
# (run_digi_reco.py --calibrateClusters), next to the clusters before the calibration (Augmented<clusters>, or
# <clusters> without shape parameters). test_calibration.py instead applies the model in Python to the clusters before
# the calibration: running both on the same events checks that the calibration in the reconstruction gives the
# expected performance.
#
# The samples have fixed energies (one file per energy, given by a pattern with {energy}), e.g. photons at 90 degrees.
# For each event the leading cluster before the calibration is used, and the same cluster after the calibration. The
# response (mean of E_cl/E_true - 1) and the resolution (sigma/(1 + mean)) are obtained with the same Gaussian fit as
# in test_calibration.py, and the resolution after the calibration is fitted vs energy with
# sigma/E = sqrt(a^2/E^2 + b^2/E + c^2) (noise a, stochastic term b, constant term c, E in GeV, sigma/E in %).
#
# Outputs, in --outdir:
#   <label>_reco.json                         responses and resolutions vs energy, fit parameters
#   plots/e_resol_reco_energy_<E>_<clusters>.pdf          E_cl/E_true - 1 before and after the calibration, with fits
#   plots/resolution_and_response_vs_energy_reco_<clusters>.pdf
#                                             resolution and response vs energy before and after the calibration, and
#                                             (with --compare) after the calibration applied in Python
#
# usage:
#   python evaluate_calibration_reco.py --input-pattern 'reco/gamma_E{energy}_th90.root' \
#       --energies 1000 10000 50000 --clusters EMBCaloClusters EMBCaloTopoClusters --outdir evaluation_reco \
#       [--compare data/calibration_with_fitparams.json]
#
# Author: Giovanni Marchiori (giovanni.marchiori@cern.ch)
#
# -------------------------------------------------------------------------------------------

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import uproot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# functions shared with test_calibration.py (fits of the response and of the resolution)
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils'))
import mva_tools  # noqa: E402


parser = argparse.ArgumentParser(description='Response and resolution of the clusters calibrated in the reconstruction')
parser.add_argument('--input-pattern', required=True,
                    help='reconstructed files, with {energy} in place of the energy in MeV')
parser.add_argument('--energies', nargs='+', type=int, required=True, help='energies of the samples (MeV)')
parser.add_argument('--clusters', nargs='+', default=['EMBCaloClusters'], help='cluster collections')
parser.add_argument('--outdir', default='evaluation_reco', help='output directory')
parser.add_argument('--label', default='calibration', help='label of the output files')
parser.add_argument('--compare', default=None,
                    help='JSON file of test_calibration.py (<label>_with_fitparams.json) with the results of the '
                    'calibration applied in Python, shown in the plots vs energy')
args = parser.parse_args()

plotdir = os.path.join(args.outdir, 'plots')
os.makedirs(plotdir, exist_ok=True)
energies = sorted(args.energies)
energies_in_gev = np.array(energies) / 1000.

# -------------------------------------------------------------------------------------------


def read_file(filename, clusters):
    """true energy, energy of the leading cluster before the calibration and of the same cluster after it"""
    with uproot.open(filename) as f:
        tree = f['events']
        branches = tree.keys(recursive=False)
        raw = f'Augmented{clusters}' if f'Augmented{clusters}' in branches else clusters
        cal = f'Calibrated{clusters}'
        if cal not in branches:
            sys.exit(f'ERROR: no collection {cal} in {filename}: was the reconstruction run with --calibrateClusters?')
        arr = tree.arrays([f'{raw}/{raw}.energy', f'{cal}/{cal}.energy'] + mva_tools.MC_BRANCHES, library='np')
    eraw_all = arr[f'{raw}/{raw}.energy']
    ecal_all = arr[f'{cal}/{cal}.energy']
    etrue_all = mva_tools.true_energies(arr)
    etrue, eraw, ecal = [], [], []
    for i in range(len(eraw_all)):
        if len(eraw_all[i]) == 0:
            continue
        if len(ecal_all[i]) != len(eraw_all[i]):
            sys.exit(f'ERROR: event {i} of {filename}: {len(eraw_all[i])} clusters in {raw}, {len(ecal_all[i])} in {cal}')
        icl = int(np.argmax(eraw_all[i]))
        etrue.append(etrue_all[i])
        eraw.append(eraw_all[i][icl])
        ecal.append(ecal_all[i][icl])
    return np.array(etrue), np.array(eraw), np.array(ecal), raw, cal, len(eraw_all)


results = dict(command=' '.join(sys.argv), date=datetime.now().isoformat(timespec='seconds'),
               input_pattern=os.path.abspath(args.input_pattern), energies=energies, collections={},
               events={}, responses_raw={}, resolutions_raw={}, resolutions_raw_err={},
               responses_cal={}, resolutions_cal={}, resolutions_cal_err={}, fitparams={})

for clusters in args.clusters:
    print(f'\nCluster collection = {clusters}')
    for key in ['events', 'responses_raw', 'resolutions_raw', 'resolutions_raw_err', 'responses_cal',
                'resolutions_cal', 'resolutions_cal_err']:
        results[key][clusters] = []
    for energy in energies:
        filename = args.input_pattern.format(energy=energy)
        etrue, eraw, ecal, raw, cal, nevents = read_file(filename, clusters)
        results['collections'][clusters] = [raw, cal]
        results['events'][clusters].append(len(etrue))
        egev = energy / 1000.
        # range of the fit as in test_calibration.py: 5 times a rough resolution around 0
        xmin, xmax, nbins = mva_tools.response_fit_range(egev)
        fig, ax = plt.subplots(figsize=(7, 5))
        out = {}
        for key, e, color, lab in [('raw', eraw, 'tab:blue', f'before calibration ({raw})'),
                                   ('cal', ecal, 'tab:orange', f'after calibration ({cal})')]:
            fit = mva_tools.fit_response(e / etrue - 1, xmin, xmax, nbins, ax, lab, color)
            results[f'responses_{key}'][clusters].append(fit['response'])
            results[f'resolutions_{key}'][clusters].append(fit['resolution'])
            results[f'resolutions_{key}_err'][clusters].append(fit['resolution_err'])
            out[key] = (fit['mu'], fit['sigma'])
        ax.text(0.03, 0.92, f'E = {egev:g} GeV, {len(etrue)} clusters ({nevents} events)', transform=ax.transAxes)
        for k, key in enumerate(['raw', 'cal']):
            ax.text(0.03, 0.85 - 0.06 * k, f'{key}: $\\mu$ = {out[key][0]:.4f}, $\\sigma$ = {out[key][1]:.4f}',
                    transform=ax.transAxes)
        ax.set_xlim(xmin, xmax)
        ax.set_xlabel('$E_{cl}/E_{true} - 1$')
        ax.legend(loc='upper right', fontsize='small')
        fig.tight_layout()
        fig.savefig(os.path.join(plotdir, f'e_resol_reco_energy_{energy}_{clusters}.pdf'))
        plt.close(fig)
        print(f'E = {egev:7.2f} GeV: {len(etrue):6d} clusters, response raw {results["responses_raw"][clusters][-1]:6.2f}%'
              f' cal {results["responses_cal"][clusters][-1]:6.2f}%, resolution raw '
              f'{results["resolutions_raw"][clusters][-1]:5.2f}% cal {results["resolutions_cal"][clusters][-1]:5.2f}%')

    # fit of the resolution after the calibration vs energy (with the noise term if there are enough points)
    res_cal = np.array(results['resolutions_cal'][clusters])
    err_cal = np.array(results['resolutions_cal_err'][clusters])
    try:
        noise = len(energies) > 3
        popts, perr = mva_tools.fit_resolution(energies_in_gev, res_cal, err_cal, noise=noise)
        names = ['a', 'b', 'c'] if noise else ['b', 'c']
        fit = {n: float(v) for n, v in zip(names, popts)}
        # uncertainties that cannot be estimated (e.g. as many points as parameters) are written as null
        fit.update({f'{n}_err': float(v) if np.isfinite(v) else None for n, v in zip(names, perr)})
    except (RuntimeError, TypeError, ValueError) as e:
        print(f'WARNING: fit of the resolution vs energy failed: {e}')
        fit = {}
    results['fitparams'][clusters] = fit
    if fit:
        print('Fit of the resolution after the calibration: ' +
              ', '.join(f'{n} = {fit[n]:.2f} +- ' + (f'{fit[n + "_err"]:.2f}%' if fit[n + '_err'] is not None else 'n/a')
                        for n in ['a', 'b', 'c'] if n in fit) +
              (' (a: noise in units of 10 MeV)' if 'a' in fit else ''))

    # plots vs energy
    compare = None
    if args.compare:
        with open(args.compare) as f:
            compare = json.load(f)
        if clusters not in compare.get('resolutions_cal', {}):
            compare = None
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 8), sharex=True)
    ax1.errorbar(energies_in_gev, results['resolutions_raw'][clusters], yerr=results['resolutions_raw_err'][clusters],
                 fmt='o', markersize=5, color='tab:blue', label='before calibration')
    ax1.errorbar(energies_in_gev, res_cal, yerr=err_cal, fmt='o', markersize=5, color='tab:orange',
                 label='calibrated in the reconstruction')
    ax2.plot(energies_in_gev, results['responses_raw'][clusters], 'o', markersize=5, color='tab:blue',
             label='before calibration')
    ax2.plot(energies_in_gev, results['responses_cal'][clusters], 'o', markersize=5, color='tab:orange',
             label='calibrated in the reconstruction')
    if compare:
        cen = np.array(compare['energies']) / 1000.
        ax1.plot(cen, compare['resolutions_cal'][clusters], 's', markersize=7, markerfacecolor='none',
                 color='tab:green', label='calibrated in Python (test_calibration.py)')
        ax2.plot(cen, compare['responses_cal'][clusters], 's', markersize=7, markerfacecolor='none',
                 color='tab:green', label='calibrated in Python (test_calibration.py)')
    if fit:
        x = np.geomspace(energies_in_gev[0], energies_in_gev[-1], 200)
        y = mva_tools.resol_curve(x, fit.get('a', 0.), fit['b'], fit['c'])
        ax1.plot(x, y, color='tab:orange', linewidth=1,
                 label='fit: ' + ', '.join(f'{n} = {fit[n]:.2f}' for n in ['a', 'b', 'c'] if n in fit))
    ax1.set_xscale('log')
    ax1.set_ylabel('Resolution [%]')
    ax1.set_title(clusters)
    ax1.legend(loc='upper right', fontsize='small')
    ax2.axhline(0, color='gray', linewidth=1)
    ax2.set_ylabel('Response - 1 [%]')
    ax2.set_xlabel('$E_{true}$ [GeV]')
    ax2.legend(loc='lower right', fontsize='small')
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, f'resolution_and_response_vs_energy_reco_{clusters}.pdf'))
    plt.close(fig)

outfile = os.path.join(args.outdir, f'{args.label}_reco.json')
with open(outfile, 'w') as f:
    json.dump(results, f, indent=2)
print(f'\nResults written to {outfile}, plots in {plotdir}')
