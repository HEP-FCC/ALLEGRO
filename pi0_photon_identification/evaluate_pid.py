#!/usr/bin/env python
# -------------------------------------------------------------------------------------------
#
# evaluate_pid.py
#
# Performance of the photon ID (photon/pi0 discrimination) on reconstructed samples of photons and pi0s, with the
# score computed in the reconstruction, by the BDT (--method bdt, default) or by TRAPPIST (--method trappist). The
# samples should be independent of those used for the training (train_BDT.py measures the performance of the BDT on a
# fraction of the training sample).
#
# BDT: PhotonIDTool (k4RecCalorimeter) applies the model to the clusters and stores its score, the probability that the
# cluster is a photon, as the last shape parameter (photonIDscore) of its output clusters, PhotonID<input clusters>
# (e.g. PhotonIDCalibratedEMBCaloClusters with --calibrateClusters --runPhotonID in run_digi_reco.py, otherwise
# PhotonIDAugmentedEMBCaloClusters).
# TRAPPIST: the clusters are first paired into resolved pi0s (PairCaloClustersPi0, --reconstructPi0s): TRAPPISTPi0-
# PhotonInference applies the model only to the clusters not paired, and stores its score, the probability that the
# cluster is a pi0, as the shape parameter ClusterTRAPPISTScore of Unpaired<input clusters>WithScore (e.g.
# UnpairedAugmentedEMBCaloClustersWithScore with --reconstructPi0s --runTRAPPIST); the paired clusters are in
# Paired<input clusters>. Here the photon score is 1 - ClusterTRAPPISTScore, and an event whose leading cluster is
# paired is a pi0 identified by the pairing (photon score -1, i.e. rejected by all the working points).
#
# As in the training, the leading cluster of each event is used (the cluster with the highest raw energy, i.e. before
# the MVA calibration, also used for the selection --emin/--emax). The true energy is that of the particle of the
# gun (the first generated particle).
#
# Outputs, in --outdir, with <prefix> = bdt-photonid or trappist:
#   <prefix>-performance-<label>.json          AUC, ROC curve, working points (score thresholds for given photon
#                                              efficiencies), photon and pi0 efficiencies vs true energy, inputs
#   plots/<prefix>-eval-score-{lin,log}-<label>.pdf   score of photons and pi0s
#   plots/<prefix>-eval-roc-<label>.pdf               pi0 efficiency vs photon efficiency (with --compare, also the
#                                                     ROC curves of other evaluations, e.g. of the BDT)
#   plots/<prefix>-eval-eff-vs-energy-<label>.pdf     photon and pi0 efficiencies vs true energy, for the working
#                                                     points (thresholds of the inclusive sample)
#   plots/<prefix>-eval-auc-vs-energy-<label>.pdf     AUC vs true energy
#
# usage:
#   python evaluate_pid.py --clusters EMBCaloClusters --gamma <reco photons>.root --pi0 <reco pi0s>.root \
#       --outdir evaluation
#   python evaluate_pid.py --method trappist --clusters EMBCaloClusters --gamma <reco photons>.root \
#       --pi0 <reco pi0s>.root --outdir evaluation --compare evaluation/bdt-photonid-performance-EMBCaloClusters.json
#
# The names of the shape parameters are read from the metadata of the files with bdt/getMetaData.sh (Key4hep). The
# script needs uproot, scikit-learn and matplotlib, e.g. the Python environment of bdt/ (see bdt/README.md).
#
# Author: Giovanni Marchiori (giovanni.marchiori@cern.ch)
#
# -------------------------------------------------------------------------------------------

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime

import numpy as np
import uproot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve


parser = argparse.ArgumentParser(description='Evaluate the photon ID on reconstructed photons and pi0s, with the score '
                                 'computed in the reconstruction by the BDT (PhotonIDTool) or by TRAPPIST')
parser.add_argument('--method', choices=['bdt', 'trappist'], default='bdt',
                    help='photon ID to evaluate: BDT (photonIDscore) or TRAPPIST (ClusterTRAPPISTScore)')
parser.add_argument('--gamma', nargs='+', required=True, help='reconstructed files of the photons (signal)')
parser.add_argument('--pi0', nargs='+', required=True, help='reconstructed files of the pi0s (background)')
parser.add_argument('--clusters', default='EMBCaloClusters',
                    help='cluster collection whose photon ID is evaluated (name of the collection of the clustering)')
parser.add_argument('--collection', default=None,
                    help='collection with the score (default: BDT: PhotonIDCalibrated<clusters> if present in the '
                    'files, otherwise PhotonIDAugmented<clusters>; TRAPPIST: UnpairedAugmented<clusters>WithScore, '
                    'otherwise Unpaired<clusters>WithScore)')
parser.add_argument('--emin', type=float, default=0., help='minimum raw energy of the leading cluster (GeV)')
parser.add_argument('--emax', type=float, default=1000., help='maximum raw energy of the leading cluster (GeV)')
parser.add_argument('--energyBins', nargs='+', type=float, default=[0, 2, 5, 10, 20, 40, 60, 80, 105],
                    help='edges of the intervals of true energy (GeV)')
parser.add_argument('--efficiencies', nargs='+', type=float, default=[0.8, 0.9, 0.95],
                    help='photon efficiencies of the working points')
parser.add_argument('--outdir', default='evaluation', help='output directory')
parser.add_argument('--label', default=None, help='label of the output files (default: the cluster collection)')
parser.add_argument('--compare', nargs='+', default=[],
                    help='JSON files of other evaluations (written by this script), whose ROC curves are drawn with this '
                    'one, e.g. the BDT when evaluating TRAPPIST on the same files')
args = parser.parse_args()

label = args.label or args.clusters
prefix = 'bdt-photonid' if args.method == 'bdt' else 'trappist'
methodName = 'BDT' if args.method == 'bdt' else 'TRAPPIST'
scoreName = 'photonIDscore' if args.method == 'bdt' else 'ClusterTRAPPISTScore'
plotdir = os.path.join(args.outdir, 'plots')
os.makedirs(plotdir, exist_ok=True)
bins = np.array(sorted(args.energyBins))

# -------------------------------------------------------------------------------------------


def read_metadata(filename, collection):
    """names of the shape parameters of a cluster collection, from the metadata of a file"""
    output = subprocess.check_output([os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bdt', 'getMetaData.sh'),
                                      filename, collection], shell=False)
    return [line.split()[1] for line in output.decode().splitlines() if len(line.split()) > 1]


def score_collection(filename):
    """collection with the score of the photon ID in a file"""
    if args.collection:
        return args.collection
    with uproot.open(filename) as f:
        branches = f['events'].keys(recursive=False)
    if args.method == 'bdt':
        candidates = [f'PhotonIDCalibrated{args.clusters}', f'PhotonIDAugmented{args.clusters}']
        options = '--runPhotonID'
    else:
        candidates = [f'UnpairedAugmented{args.clusters}WithScore', f'Unpaired{args.clusters}WithScore']
        options = '--reconstructPi0s --runTRAPPIST'
    for name in candidates:
        if name in branches:
            return name
    sys.exit(f'ERROR: none of the collections {candidates} in {filename}: was the reconstruction run with {options}?')


def read_files(filenames, particle):
    """true energy, raw energy and photon score of the leading cluster of the events of the files, and whether it is
    paired into a resolved pi0 (TRAPPIST)"""
    etrue, eraw, score, paired = [], [], [], []
    nevents = nnocluster = 0
    collection = None
    for filename in filenames:
        col = score_collection(filename)
        if collection is None:
            collection = col
        elif col != collection:
            sys.exit(f'ERROR: collection {col} in {filename}, {collection} in the previous files')
        names = read_metadata(filename, col)
        if scoreName not in names:
            sys.exit(f'ERROR: no shape parameter {scoreName} in collection {col} of {filename} (shape parameters: '
                     f'{names})')
        iscore = names.index(scoreName)
        iraw = names.index('rawE') if 'rawE' in names else None
        branches = [f'{col}/{col}.energy', f'{col}/{col}.shapeParameters_begin', f'_{col}_shapeParameters',
                    'MCParticles/MCParticles.generatorStatus', 'MCParticles/MCParticles.momentum.x',
                    'MCParticles/MCParticles.momentum.y', 'MCParticles/MCParticles.momentum.z',
                    'MCParticles/MCParticles.mass']
        # TRAPPIST: the clusters paired into resolved pi0s, which have no score
        pairedCol = None
        if args.method == 'trappist':
            pairedCol = col.replace('Unpaired', 'Paired', 1).removesuffix('WithScore')
            branches.append(f'{pairedCol}/{pairedCol}.energy')
        print(f'{particle}: {filename}\n  collection {col}, {scoreName} in position {iscore}, rawE in position {iraw}'
              + (f', paired clusters in {pairedCol}' if pairedCol else ''))
        with uproot.open(filename) as f:
            arr = f['events'].arrays(branches, library='np')
        ecl = arr[f'{col}/{col}.energy']
        begin = arr[f'{col}/{col}.shapeParameters_begin']
        pars = arr[f'_{col}_shapeParameters']
        epaired = arr[f'{pairedCol}/{pairedCol}.energy'] if pairedCol else None
        status = arr['MCParticles/MCParticles.generatorStatus']
        px, py, pz = (arr[f'MCParticles/MCParticles.momentum.{c}'] for c in 'xyz')
        mass = arr['MCParticles/MCParticles.mass']
        for i in range(len(ecl)):
            nevents += 1
            npaired = len(epaired[i]) if pairedCol else 0
            if len(ecl[i]) == 0 and npaired == 0:
                nnocluster += 1
                continue
            # raw energy of the clusters (before the MVA calibration, as in the training)
            eclraw = np.array([pars[i][b + iraw] for b in begin[i]]) if iraw is not None else np.asarray(ecl[i])
            emaxPaired = max(epaired[i]) if npaired else -1.
            if len(eclraw) == 0 or emaxPaired > max(eclraw):
                # TRAPPIST: the leading cluster is paired into a resolved pi0
                elead, sgamma, ispaired = emaxPaired, -1., True
            else:
                icl = int(np.argmax(eclraw))
                sc = pars[i][begin[i][icl] + iscore]
                elead, sgamma, ispaired = eclraw[icl], (sc if args.method == 'bdt' else 1. - sc), False
            if not args.emin < elead < args.emax:
                continue
            # particle of the gun: the first generated particle
            ip = int(np.argmax(status[i] == 1)) if len(status[i]) else 0
            etrue.append(np.sqrt(px[i][ip]**2 + py[i][ip]**2 + pz[i][ip]**2 + mass[i][ip]**2))
            eraw.append(elead)
            score.append(sgamma)
            paired.append(ispaired)
    print(f'{particle}: {nevents} events, {nnocluster} without clusters, {len(score)} selected '
          f'({args.emin} < E_raw < {args.emax} GeV)' + (f', leading cluster paired in {sum(paired)}' if args.method ==
                                                        'trappist' else '') + '\n')
    if not score:
        sys.exit(f'ERROR: no selected {particle} clusters')
    return dict(etrue=np.array(etrue), eraw=np.array(eraw), score=np.array(score), paired=np.array(paired),
                collection=collection, events=nevents, selected=len(score), npaired=int(sum(paired)))


def efficiency(passed, total):
    """efficiency and its binomial uncertainty"""
    if total == 0:
        return float('nan'), float('nan')
    eff = passed / total
    return eff, np.sqrt(eff * (1 - eff) / total)


# -------------------------------------------------------------------------------------------

gamma = read_files(args.gamma, 'gamma')
pi0 = read_files(args.pi0, 'pi0')
y = np.concatenate([np.ones(len(gamma['score'])), np.zeros(len(pi0['score']))])
s = np.concatenate([gamma['score'], pi0['score']])
auc = roc_auc_score(y, s)
fpr, tpr, _ = roc_curve(y, s)
print(f'AUC = {auc:.4f}')
# TRAPPIST: AUC of the events whose leading cluster is not paired, i.e. of TRAPPIST alone (the AUC above is that of
# the chain pairing + TRAPPIST)
aucNotPaired = None
if args.method == 'trappist':
    notPaired = np.concatenate([~gamma['paired'], ~pi0['paired']])
    if len(set(y[notPaired])) == 2:
        aucNotPaired = roc_auc_score(y[notPaired], s[notPaired])
        print(f'AUC of the events whose leading cluster is not paired (TRAPPIST alone) = {aucNotPaired:.4f}')

# working points: score thresholds giving the photon efficiencies on the whole sample
workingPoints = []
for eff in args.efficiencies:
    threshold = float(np.quantile(gamma['score'], 1 - eff))
    effg = efficiency(np.sum(gamma['score'] >= threshold), len(gamma['score']))
    effp = efficiency(np.sum(pi0['score'] >= threshold), len(pi0['score']))
    workingPoints.append(dict(photonEfficiency=eff, threshold=threshold, photonEfficiencyMeasured=effg[0],
                              pi0Efficiency=effp[0], pi0EfficiencyError=effp[1]))
    print(f'photon efficiency {100 * eff:.0f}%: score > {threshold:.4f}, pi0 efficiency = '
          f'{100 * effp[0]:.2f} +- {100 * effp[1]:.2f}%')

# performance in intervals of true energy
energyBins = []
for lo, hi in zip(bins[:-1], bins[1:]):
    g = gamma['score'][(gamma['etrue'] >= lo) & (gamma['etrue'] < hi)]
    p = pi0['score'][(pi0['etrue'] >= lo) & (pi0['etrue'] < hi)]
    entry = dict(emin=float(lo), emax=float(hi), photons=len(g), pi0s=len(p),
                 auc=float(roc_auc_score(np.r_[np.ones(len(g)), np.zeros(len(p))], np.r_[g, p]))
                 if len(g) and len(p) else float('nan'),
                 workingPoints=[])
    for wp in workingPoints:
        effg = efficiency(np.sum(g >= wp['threshold']), len(g))
        effp = efficiency(np.sum(p >= wp['threshold']), len(p))
        entry['workingPoints'].append(dict(photonEfficiency=effg[0], photonEfficiencyError=effg[1],
                                           pi0Efficiency=effp[0], pi0EfficiencyError=effp[1]))
    energyBins.append(entry)

print('\nPerformance vs true energy (efficiencies for the thresholds of the working points):')
header = '  E [GeV]       photons    pi0s     AUC  ' + ''.join(f'  eff(g) eff(pi0) @{100 * e:.0f}%' for e in args.efficiencies)
print(header)
for b in energyBins:
    line = f'  {b["emin"]:5.1f}-{b["emax"]:5.1f}  {b["photons"]:8d}  {b["pi0s"]:6d}  {b["auc"]:6.3f}  '
    line += ''.join(f'  {100 * w["photonEfficiency"]:6.1f}  {100 * w["pi0Efficiency"]:6.1f}     ' for w in b['workingPoints'])
    print(line)

# -------------------------------------------------------------------------------------------
# plots

colors = {'gamma': 'tab:blue', 'pi0': 'tab:orange'}
title = f'{methodName}: {gamma["collection"]}'

for scale in ['lin', 'log']:
    fig, ax = plt.subplots(figsize=(7, 5))
    # only the clusters with a score (TRAPPIST: not paired); bins over the range of the scores (a poorly trained model
    # has scores in a narrow interval around 0.5)
    sg = gamma['score'][~gamma['paired']]
    sp = pi0['score'][~pi0['paired']]
    hbins = np.linspace(min(np.r_[sg, sp]), max(np.r_[sg, sp]), 51)
    paired = {k: (f', {d["npaired"]} paired' if args.method == 'trappist' else '') for k, d in [('gamma', gamma), ('pi0', pi0)]}
    ax.hist(sg, bins=hbins, histtype='step', linewidth=2, density=True, color=colors['gamma'],
            label=f'photons ({len(sg)}{paired["gamma"]})')
    ax.hist(sp, bins=hbins, histtype='step', linewidth=2, density=True, color=colors['pi0'],
            label=f'$\\pi^0$ ({len(sp)}{paired["pi0"]})')
    if scale == 'log':
        ax.set_yscale('log')
    ax.set_xlabel('Photon ID score (BDT)' if args.method == 'bdt' else 'Photon score (1 - TRAPPIST score)')
    ax.set_ylabel('Normalised entries')
    ax.set_title(title)
    ax.legend(loc='best')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plotdir, f'{prefix}-eval-score-{scale}-{label}.pdf'))
    plt.close(fig)

# ROC curve, also saved in the results at 201 photon efficiencies (for --compare)
rocGrid = np.linspace(0, 1, 201)
rocPi0 = np.interp(rocGrid, tpr, fpr)
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(tpr, fpr, linewidth=2, color=colors['gamma'], label=f'{methodName} {gamma["collection"]}, AUC = {auc:.4f}')
for k, other in enumerate(args.compare):
    with open(other) as f:
        o = json.load(f)
    if not o.get('roc'):
        print(f'WARNING: no ROC curve in {other}, not drawn')
        continue
    ax.plot(o['roc']['photonEfficiency'], o['roc']['pi0Efficiency'], linewidth=2, linestyle='--', color=f'C{k + 2}',
            label=f'{o.get("methodName", "BDT")} {o["collection"]}, AUC = {o["auc"]:.4f}')
for wp in workingPoints:
    ax.plot(wp['photonEfficiencyMeasured'], wp['pi0Efficiency'], 'o', color='black', markersize=5)
    ax.annotate(f'{100 * wp["pi0Efficiency"]:.1f}%', (wp['photonEfficiencyMeasured'], wp['pi0Efficiency']),
                textcoords='offset points', xytext=(-40, 5))
ax.set_yscale('log')
ax.set_xlim(0.5, 1)
ax.set_xlabel('Photon efficiency')
ax.set_ylabel('$\\pi^0$ efficiency')
ax.set_title(title)
ax.legend(loc='upper left', fontsize='small')
ax.grid(alpha=0.3, which='both')
fig.tight_layout()
fig.savefig(os.path.join(plotdir, f'{prefix}-eval-roc-{label}.pdf'))
plt.close(fig)

centers = 0.5 * (bins[:-1] + bins[1:])
halfwidths = 0.5 * (bins[1:] - bins[:-1])
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 8), sharex=True)
for k, wp in enumerate(workingPoints):
    lab = f'{100 * wp["photonEfficiency"]:.0f}% (score > {wp["threshold"]:.3f})'
    for ax, key in [(ax1, 'photon'), (ax2, 'pi0')]:
        eff = np.array([b['workingPoints'][k][f'{key}Efficiency'] for b in energyBins])
        err = np.array([b['workingPoints'][k][f'{key}EfficiencyError'] for b in energyBins])
        ax.errorbar(centers, eff, xerr=halfwidths, yerr=err, fmt='o', markersize=4, label=lab)
ax1.set_ylabel('Photon efficiency')
ax2.set_ylabel('$\\pi^0$ efficiency')
ax2.set_xlabel('True energy [GeV]')
ax1.set_title(f'{title}, working points', fontsize='medium')
ax1.legend(loc='lower right', fontsize='small')
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(plotdir, f'{prefix}-eval-eff-vs-energy-{label}.pdf'))
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5))
ax.errorbar(centers, [b['auc'] for b in energyBins], xerr=halfwidths, fmt='o', markersize=4, color=colors['gamma'])
ax.set_xlabel('True energy [GeV]')
ax.set_ylabel('AUC')
ax.set_title(title)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(plotdir, f'{prefix}-eval-auc-vs-energy-{label}.pdf'))
plt.close(fig)

# -------------------------------------------------------------------------------------------
# results

results = dict(
    command=' '.join(sys.argv),
    date=datetime.now().isoformat(timespec='seconds'),
    method=args.method,
    methodName=methodName,
    scoreName=scoreName,
    clusters=args.clusters,
    collection=gamma['collection'],
    gammaFiles=[os.path.abspath(f) for f in args.gamma],
    pi0Files=[os.path.abspath(f) for f in args.pi0],
    rawEnergyRange=[args.emin, args.emax],
    # TRAPPIST: pairedLeading = events whose leading cluster is paired into a resolved pi0
    photons=dict(events=gamma['events'], selected=gamma['selected'], pairedLeading=gamma['npaired']),
    pi0s=dict(events=pi0['events'], selected=pi0['selected'], pairedLeading=pi0['npaired']),
    auc=auc,
    aucNotPaired=aucNotPaired,
    roc=dict(photonEfficiency=rocGrid.tolist(), pi0Efficiency=rocPi0.tolist()),
    workingPoints=workingPoints,
    energyBins=energyBins,
)


def finite(obj):
    """the results with the values that are not finite (e.g. empty energy intervals) as null, to have valid JSON"""
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [finite(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


outfile = os.path.join(args.outdir, f'{prefix}-performance-{label}.json')
with open(outfile, 'w') as f:
    json.dump(finite(results), f, indent=2)
print(f'\nResults written to {outfile}, plots in {plotdir}')
