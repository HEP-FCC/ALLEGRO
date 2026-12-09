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
# expected performance. Without Calibrated<clusters> in the files (reconstruction without --calibrateClusters), only
# the clusters before the calibration are evaluated. The script also gives the theta and phi resolutions of the
# clusters, and compares the cluster collections (e.g. sliding-window and topo clusters).
#
# The samples have fixed energies (one file per energy, given by a pattern with {energy}), e.g. photons at 90 degrees.
# For each event the leading cluster before the calibration is used, and the same cluster after the calibration. The
# response (mean of E_cl/E_true - 1) and the resolution (sigma/(1 + mean)) are obtained with the same Gaussian fit as
# in test_calibration.py, and the resolution is fitted vs energy with sigma/E = sqrt(a^2/E^2 + b^2/E + c^2) (noise a,
# stochastic term b, constant term c, E in GeV, sigma/E in %). The angular responses (means) and resolutions (sigmas)
# are those of a Gaussian fit of theta_cl - theta_true and phi_cl - phi_true (in mrad, the true direction being that
# of the particle of the gun, the cluster direction that of its position seen from the origin), fitted vs energy
# with the same function.
#
# Outputs, in --outdir:
#   <label>_reco.json                         responses and resolutions vs energy, fit parameters
#   plots/e_resol_reco_energy_<E>_<clusters>.pdf          E_cl/E_true - 1 before and after the calibration, with fits
#   plots/angle_resol_reco_energy_<E>_<clusters>.pdf      theta_cl - theta_true and phi_cl - phi_true, with fits
#   plots/resolution_and_response_vs_energy_reco_<clusters>.pdf
#                                             resolution and response vs energy before and after the calibration, and
#                                             (with --compare) after the calibration applied in Python
#   plots/resolution_and_response_vs_energy_reco.pdf      the same for all the cluster collections
#   plots/angular_resolution_vs_energy_reco.pdf           theta and phi resolutions and responses vs energy, for all
#                                                         the cluster collections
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


parser = argparse.ArgumentParser(description='Energy and angular responses and resolutions of the clusters of the '
                                 'reconstruction, before and after the MVA calibration')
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
ANGLES = ['theta', 'phi']
ANGLE_SYMBOLS = {'theta': r'\theta', 'phi': r'\phi'}

# -------------------------------------------------------------------------------------------


def read_file(filename, clusters):
    """For the events with at least one cluster: true energy, energy of the leading cluster before the calibration
    and of the same cluster after it (None without calibrated clusters), differences between the reconstructed and the
    true theta and phi. Also returns the names of the collections and the number of events"""
    with uproot.open(filename) as f:
        tree = f['events']
        branches = tree.keys(recursive=False)
        raw = f'Augmented{clusters}' if f'Augmented{clusters}' in branches else clusters
        if raw not in branches:
            sys.exit(f'ERROR: no collection {clusters} or Augmented{clusters} in {filename}')
        cal = f'Calibrated{clusters}' if f'Calibrated{clusters}' in branches else None
        names = [f'{raw}/{raw}.energy'] + [f'{raw}/{raw}.position.{c}' for c in 'xyz'] + mva_tools.MC_BRANCHES
        if cal:
            names.append(f'{cal}/{cal}.energy')
        arr = tree.arrays(names, library='np')
    eraw_all = arr[f'{raw}/{raw}.energy']
    x_all, y_all, z_all = (arr[f'{raw}/{raw}.position.{c}'] for c in 'xyz')
    ecal_all = arr[f'{cal}/{cal}.energy'] if cal else None
    etrue_all, theta_true_all, phi_true_all = mva_tools.true_kinematics(arr)
    out = dict(etrue=[], eraw=[], ecal=[], theta=[], phi=[])
    for i in range(len(eraw_all)):
        if len(eraw_all[i]) == 0:
            continue
        if cal and len(ecal_all[i]) != len(eraw_all[i]):
            sys.exit(f'ERROR: event {i} of {filename}: {len(eraw_all[i])} clusters in {raw}, {len(ecal_all[i])} in {cal}')
        icl = int(np.argmax(eraw_all[i]))
        out['etrue'].append(etrue_all[i])
        out['eraw'].append(eraw_all[i][icl])
        if cal:
            out['ecal'].append(ecal_all[i][icl])
        x, y, z = x_all[i][icl], y_all[i][icl], z_all[i][icl]
        out['theta'].append(np.arctan2(np.hypot(x, y), z) - theta_true_all[i])
        # difference in phi in [-pi, pi)
        out['phi'].append((np.arctan2(y, x) - phi_true_all[i] + np.pi) % (2 * np.pi) - np.pi)
    out = {k: np.array(v) for k, v in out.items()}
    if not cal:
        out['ecal'] = None
    return out, raw, cal, len(eraw_all)


def fit_vs_energy(resolutions, errors, what):
    """fit of the resolutions vs energy (with the noise term if there are enough points): dict with the parameters
    and their uncertainties (null if they cannot be estimated), empty if the fit fails"""
    try:
        noise = len(energies) > 3
        popts, perr = mva_tools.fit_resolution(energies_in_gev, np.array(resolutions), np.array(errors), noise=noise)
        names = ['a', 'b', 'c'] if noise else ['b', 'c']
        fit = {n: float(v) for n, v in zip(names, popts)}
        # uncertainties that cannot be estimated (e.g. as many points as parameters) are written as null
        fit.update({f'{n}_err': float(v) if np.isfinite(v) else None for n, v in zip(names, perr)})
    except (RuntimeError, TypeError, ValueError) as e:
        print(f'WARNING: fit of the {what} vs energy failed: {e}')
        return {}
    return fit


def fit_label(fit, unit='%'):
    return 'fit: ' + ', '.join(f'{n} = {fit[n]:.2f}' for n in ['a', 'b', 'c'] if n in fit) + \
        ('' if unit == '%' else f' ({unit})')


def draw_fit(ax, fit, color, linestyle='-', label=None):
    x = np.geomspace(energies_in_gev[0], energies_in_gev[-1], 200)
    ax.plot(x, mva_tools.resol_curve(x, fit.get('a', 0.), fit['b'], fit['c']), color=color, linewidth=1,
            linestyle=linestyle, label=label)


def print_fit(fit, what):
    if fit:
        print(f'Fit of the {what}: ' +
              ', '.join(f'{n} = {fit[n]:.2f} +- ' + (f'{fit[n + "_err"]:.2f}' if fit[n + '_err'] is not None else 'n/a')
                        for n in ['a', 'b', 'c'] if n in fit))


results = dict(command=' '.join(sys.argv), date=datetime.now().isoformat(timespec='seconds'),
               input_pattern=os.path.abspath(args.input_pattern), energies=energies, collections={},
               events={}, responses_raw={}, resolutions_raw={}, resolutions_raw_err={},
               responses_cal={}, resolutions_cal={}, resolutions_cal_err={}, fitparams={}, fitparams_raw={})
for angle in ANGLES:
    for key in [f'responses_{angle}', f'resolutions_{angle}', f'resolutions_{angle}_err', f'fitparams_{angle}']:
        results[key] = {}

for clusters in args.clusters:
    print(f'\nCluster collection = {clusters}')
    for key in ['events', 'responses_raw', 'resolutions_raw', 'resolutions_raw_err', 'responses_cal',
                'resolutions_cal', 'resolutions_cal_err'] + \
            [key for angle in ANGLES for key in [f'responses_{angle}', f'resolutions_{angle}', f'resolutions_{angle}_err']]:
        results[key][clusters] = []
    calibrated = None
    for energy in energies:
        filename = args.input_pattern.format(energy=energy)
        data, raw, cal, nevents = read_file(filename, clusters)
        if calibrated is None:
            calibrated = cal is not None
            if not calibrated:
                print(f'WARNING: no Calibrated{clusters} in the files (reconstruction without --calibrateClusters): '
                      'only the clusters before the calibration are evaluated')
        elif calibrated != (cal is not None):
            sys.exit(f'ERROR: Calibrated{clusters} is in some files and not in others ({filename})')
        etrue = data['etrue']
        results['collections'][clusters] = [raw, cal]
        results['events'][clusters].append(len(etrue))
        egev = energy / 1000.

        # energy: range of the fit as in test_calibration.py, 5 times a rough resolution around 0
        xmin, xmax, nbins = mva_tools.response_fit_range(egev)
        fig, ax = plt.subplots(figsize=(7, 5))
        out = {}
        samples = [('raw', data['eraw'], 'tab:blue', f'before calibration ({raw})')]
        if calibrated:
            samples.append(('cal', data['ecal'], 'tab:orange', f'after calibration ({cal})'))
        for key, e, color, lab in samples:
            fit = mva_tools.fit_response(e / etrue - 1, xmin, xmax, nbins, ax, lab, color)
            results[f'responses_{key}'][clusters].append(fit['response'])
            results[f'resolutions_{key}'][clusters].append(fit['resolution'])
            results[f'resolutions_{key}_err'][clusters].append(fit['resolution_err'])
            out[key] = (fit['mu'], fit['sigma'])
        ax.text(0.03, 0.92, f'E = {egev:g} GeV, {len(etrue)} clusters ({nevents} events)', transform=ax.transAxes)
        for k, key in enumerate(out):
            ax.text(0.03, 0.85 - 0.06 * k, f'{key}: $\\mu$ = {out[key][0]:.4f}, $\\sigma$ = {out[key][1]:.4f}',
                    transform=ax.transAxes)
        ax.set_xlim(xmin, xmax)
        ax.set_xlabel('$E_{cl}/E_{true} - 1$')
        ax.legend(loc='upper right', fontsize='small')
        fig.tight_layout()
        fig.savefig(os.path.join(plotdir, f'e_resol_reco_energy_{energy}_{clusters}.pdf'))
        plt.close(fig)

        # angles (in mrad): range of the fit from a robust estimate of the resolution
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, angle in zip(axes, ANGLES):
            delta = data[angle] * 1000.
            amin, amax, anbins = mva_tools.angle_fit_range(delta)
            fit = mva_tools.fit_response(delta, amin, amax, anbins, ax, raw, 'tab:blue')
            results[f'responses_{angle}'][clusters].append(fit['mu'])
            results[f'resolutions_{angle}'][clusters].append(fit['sigma'])
            results[f'resolutions_{angle}_err'][clusters].append(fit['sigma_err'])
            ax.text(0.03, 0.92, f'E = {egev:g} GeV, {len(etrue)} clusters', transform=ax.transAxes)
            ax.text(0.03, 0.85, f'$\\mu$ = {fit["mu"]:.3f}, $\\sigma$ = {fit["sigma"]:.3f} mrad', transform=ax.transAxes)
            ax.set_xlim(amin, amax)
            ax.set_xlabel(f'${ANGLE_SYMBOLS[angle]}_{{cl}} - {ANGLE_SYMBOLS[angle]}_{{true}}$ [mrad]')
            ax.legend(loc='upper right', fontsize='small')
        fig.tight_layout()
        fig.savefig(os.path.join(plotdir, f'angle_resol_reco_energy_{energy}_{clusters}.pdf'))
        plt.close(fig)

        line = f'E = {egev:7.2f} GeV: {len(etrue):6d} clusters, response raw {results["responses_raw"][clusters][-1]:6.2f}%'
        if calibrated:
            line += f' cal {results["responses_cal"][clusters][-1]:6.2f}%'
        line += f', resolution raw {results["resolutions_raw"][clusters][-1]:5.2f}%'
        if calibrated:
            line += f' cal {results["resolutions_cal"][clusters][-1]:5.2f}%'
        line += ', resolution theta {:.3f} phi {:.3f} mrad'.format(results['resolutions_theta'][clusters][-1],
                                                                   results['resolutions_phi'][clusters][-1])
        print(line)

    # fits of the resolutions vs energy (with the noise term if there are enough points)
    fit_raw = fit_vs_energy(results['resolutions_raw'][clusters], results['resolutions_raw_err'][clusters],
                            'resolution before the calibration')
    results['fitparams_raw'][clusters] = fit_raw
    print_fit(fit_raw, 'resolution before the calibration (%, a: noise in units of 10 MeV)')
    fit = {}
    if calibrated:
        fit = fit_vs_energy(results['resolutions_cal'][clusters], results['resolutions_cal_err'][clusters],
                            'resolution after the calibration')
        print_fit(fit, 'resolution after the calibration (%, a: noise in units of 10 MeV)')
    results['fitparams'][clusters] = fit
    for angle in ANGLES:
        results[f'fitparams_{angle}'][clusters] = fit_vs_energy(results[f'resolutions_{angle}'][clusters],
                                                               results[f'resolutions_{angle}_err'][clusters],
                                                               f'{angle} resolution')
        print_fit(results[f'fitparams_{angle}'][clusters], f'{angle} resolution (mrad)')

    # plots vs energy
    compare = None
    if args.compare and calibrated:
        with open(args.compare) as f:
            compare = json.load(f)
        if clusters not in compare.get('resolutions_cal', {}):
            compare = None
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 8), sharex=True)
    ax1.errorbar(energies_in_gev, results['resolutions_raw'][clusters], yerr=results['resolutions_raw_err'][clusters],
                 fmt='o', markersize=5, color='tab:blue', label='before calibration')
    ax2.plot(energies_in_gev, results['responses_raw'][clusters], 'o', markersize=5, color='tab:blue',
             label='before calibration')
    if calibrated:
        ax1.errorbar(energies_in_gev, results['resolutions_cal'][clusters],
                     yerr=results['resolutions_cal_err'][clusters], fmt='o', markersize=5, color='tab:orange',
                     label='calibrated in the reconstruction')
        ax2.plot(energies_in_gev, results['responses_cal'][clusters], 'o', markersize=5, color='tab:orange',
                 label='calibrated in the reconstruction')
    if compare:
        cen = np.array(compare['energies']) / 1000.
        ax1.plot(cen, compare['resolutions_cal'][clusters], 's', markersize=7, markerfacecolor='none',
                 color='tab:green', label='calibrated in Python (test_calibration.py)')
        ax2.plot(cen, compare['responses_cal'][clusters], 's', markersize=7, markerfacecolor='none',
                 color='tab:green', label='calibrated in Python (test_calibration.py)')
    if fit_raw:
        draw_fit(ax1, fit_raw, 'tab:blue', '--', fit_label(fit_raw))
    if fit:
        draw_fit(ax1, fit, 'tab:orange', '-', fit_label(fit))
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

# comparison of the cluster collections: energy (before the calibration: open markers, dashed fits; after the
# calibration: full markers, full lines) and angles
colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 8), sharex=True)
for i, clusters in enumerate(args.clusters):
    color = colors[i % len(colors)]
    samples = [('raw', 'none', '--', 'fitparams_raw', 'before calibration')]
    if results['resolutions_cal'][clusters]:
        samples.append(('cal', color, '-', 'fitparams', 'calibrated'))
    for key, face, linestyle, fitkey, what in samples:
        ax1.errorbar(energies_in_gev, results[f'resolutions_{key}'][clusters],
                     yerr=results[f'resolutions_{key}_err'][clusters], fmt='o', markersize=5, color=color,
                     markerfacecolor=face, label=f'{clusters}, {what}')
        ax2.plot(energies_in_gev, results[f'responses_{key}'][clusters], 'o', markersize=5, color=color,
                 markerfacecolor=face, label=f'{clusters}, {what}')
        if results[fitkey][clusters]:
            draw_fit(ax1, results[fitkey][clusters], color, linestyle)
ax1.set_xscale('log')
ax1.set_ylabel('Resolution [%]')
ax1.legend(loc='upper right', fontsize='small')
ax2.axhline(0, color='gray', linewidth=1)
ax2.set_ylabel('Response - 1 [%]')
ax2.set_xlabel('$E_{true}$ [GeV]')
ax2.legend(loc='lower right', fontsize='small')
for ax in (ax1, ax2):
    ax.grid(alpha=0.3, which='both')
fig.tight_layout()
fig.savefig(os.path.join(plotdir, 'resolution_and_response_vs_energy_reco.pdf'))
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
for j, angle in enumerate(ANGLES):
    ax1, ax2 = axes[0][j], axes[1][j]
    for i, clusters in enumerate(args.clusters):
        color = colors[i % len(colors)]
        ax1.errorbar(energies_in_gev, results[f'resolutions_{angle}'][clusters],
                     yerr=results[f'resolutions_{angle}_err'][clusters], fmt='o', markersize=5, color=color,
                     label=clusters)
        fit_angle = results[f'fitparams_{angle}'][clusters]
        if fit_angle:
            draw_fit(ax1, fit_angle, color, '-', fit_label(fit_angle, 'mrad'))
        ax2.plot(energies_in_gev, results[f'responses_{angle}'][clusters], 'o', markersize=5, color=color,
                 label=clusters)
    ax1.set_xscale('log')
    ax1.set_ylabel(f'${ANGLE_SYMBOLS[angle]}$ resolution [mrad]')
    ax1.legend(loc='upper right', fontsize='small')
    ax2.axhline(0, color='gray', linewidth=1)
    ax2.set_ylabel(f'${ANGLE_SYMBOLS[angle]}_{{cl}} - {ANGLE_SYMBOLS[angle]}_{{true}}$ [mrad]')
    ax2.set_xlabel('$E_{true}$ [GeV]')
    ax2.legend(loc='lower right', fontsize='small')
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3, which='both')
fig.tight_layout()
fig.savefig(os.path.join(plotdir, 'angular_resolution_vs_energy_reco.pdf'))
plt.close(fig)

outfile = os.path.join(args.outdir, f'{args.label}_reco.json')
with open(outfile, 'w') as f:
    json.dump(mva_tools.finite(results), f, indent=2)
print(f'\nResults written to {outfile}, plots in {plotdir}')
