#!/usr/bin/env python
# coding: utf-8

# Azimuthal angle resolution and bias of the photon clusters, from the
# stored cluster position (no correction), for the evaluation samples of
# both detectors and for the standard and re-centred reconstructions.
#
# For each energy: dphi = phi_cl - phi_true wrapped to (-pi, pi], in mrad;
# bias = median (bootstrap error) and mean of the Gaussian core; resolution
# = half of the 16-84% quantile range (bootstrap error) and sigma of the
# Gaussian core (fitted iteratively in mu +/- 2.5 sigma). The resolution vs
# energy is fitted with a/sqrt(E) (+) c.
#
# The phi cells are 2 merged modules: 2 pi / 768 = 8.18 mrad.

import os
import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

from scurve_common import read_sample, samples_dir, setting

#-----------------
# overall settings
#-----------------
# folder containing the samples paper_<config>/ (default: fullsim/run, for ALLEGRO in
# fullsim/ALLEGRO and the script run from direction/); option --samples-dir
samplesDir = samples_dir('../../run')
configs = setting('configs', {'LArPb': 'LAr/Pb', 'LKrW': 'LKr/W'})
samples = setting('samples', [('standard', 'clusters_for_angle'),
                              ('re-centred theta', 'clusters_for_angle_recentered_theta')])
energies = setting('energies', [1000, 5000, 10000, 20000, 30000, 50000, 75000, 100000])  # MeV
filePattern = 'reconstruction_energy_{}_thetaMinMax_40.0_140.0_particle_gamma.root'
nBootstrap = 100
fitCoreNsigma = 2.5
fitCoreIterations = 3
phiCellWidth = 2*np.pi/768

plotDir = 'plots/phi/'
resultsFile = 'results/phi_resolution.json'


# ============================================================
# Helper functions
# ============================================================

def gaussian(x, norm, mu, sigma):
    return norm*np.exp(-0.5*((x - mu)/sigma)**2)

def core_fit(values):
    """Mean and sigma (with errors) of the Gaussian core."""
    mu = np.median(values)
    sigma = 0.5*np.diff(np.percentile(values, [16, 84]))[0]
    for _ in range(fitCoreIterations):
        counts, edges = np.histogram(values, bins=60, range=(mu - fitCoreNsigma*sigma,
                                                             mu + fitCoreNsigma*sigma))
        x = 0.5*(edges[:-1] + edges[1:])
        popt, pcov = curve_fit(gaussian, x, counts, p0=[counts.max(), mu, sigma],
                               sigma=np.sqrt(np.maximum(counts, 1)))
        mu, sigma = popt[1], abs(popt[2])
        mu_err, sigma_err = np.sqrt(pcov[1, 1]), np.sqrt(pcov[2, 2])
    return mu, mu_err, sigma, sigma_err

def bootstrap(values, statistic, n=nBootstrap, seed=0):
    rng = np.random.default_rng(seed)
    boot = [statistic(rng.choice(values, size=len(values), replace=True)) for _ in range(n)]
    return statistic(values), float(np.std(boot))

def half_width(v):
    return 0.5*np.diff(np.percentile(v, [16, 84]))[0]

def resolution_function(e, a, c):
    return np.sqrt(a*a/e + c*c)


#======================================================
# Compute
#======================================================

os.makedirs(plotDir, exist_ok=True)
results = {}
e_gev = np.array(energies)/1000.
for config in configs:
    for sample, directory in samples:
        path = f'{samplesDir}/paper_{config}/{directory}/'
        if not os.path.isdir(path):
            continue
        key = f'{config}, {sample}'
        r = {k: [] for k in ['median', 'median_err', 'mean', 'mean_err', 'q68', 'q68_err',
                             'sigma', 'sigma_err', 'rms']}
        dphis = {}
        for energy in energies:
            data, _ = read_sample(path + filePattern.format(energy))
            dphi = 1e3*np.angle(np.exp(1j*(data['phi_cl'] - data['phi_part'])))
            dphis[energy] = dphi
            median, median_err = bootstrap(dphi, np.median)
            q68, q68_err = bootstrap(dphi, half_width)
            mu, mu_err, sigma, sigma_err = core_fit(dphi)
            for name, value in [('median', median), ('median_err', median_err), ('mean', mu),
                                ('mean_err', mu_err), ('q68', q68), ('q68_err', q68_err),
                                ('sigma', sigma), ('sigma_err', sigma_err), ('rms', np.std(dphi))]:
                r[name].append(float(value))
        for name, err in [('q68', 'q68_err'), ('sigma', 'sigma_err')]:
            popt, pcov = curve_fit(resolution_function, e_gev, r[name], sigma=r[err],
                                   p0=[r[name][0], r[name][-1]], absolute_sigma=True)
            r['fit_' + name] = [float(abs(popt[0])), float(abs(popt[1]))]
            r['fit_' + name + '_err'] = np.sqrt(np.diag(pcov)).tolist()
        results[key] = r
        r['dphi'] = dphis

        print(f'== {key}: dphi [mrad]')
        print(f'{"E [GeV]":>8s} {"median":>16s} {"core mean":>16s} {"q68":>16s} {"core sigma":>16s} {"RMS":>8s}')
        for i, e in enumerate(e_gev):
            print(f'{e:8g} {r["median"][i]:+8.4f}+-{r["median_err"][i]:.4f} {r["mean"][i]:+8.4f}+-{r["mean_err"][i]:.4f} '
                  f'{r["q68"][i]:8.4f}+-{r["q68_err"][i]:.4f} {r["sigma"][i]:8.4f}+-{r["sigma_err"][i]:.4f} '
                  f'{r["rms"][i]:8.3f}')
        print(f'   fit q68  : a = {r["fit_q68"][0]:.3f}, c = {r["fit_q68"][1]:.4f} mrad')
        print(f'   fit sigma: a = {r["fit_sigma"][0]:.3f}, c = {r["fit_sigma"][1]:.4f} mrad')


#======================================================
# Plots
#======================================================

markers = ['o', 's', '^', 'D']
xfit = np.exp(np.linspace(np.log(e_gev[0]), np.log(e_gev[-1]), 200))

# resolution vs energy, both estimators
for name, label in [('q68', '16-84% half width'), ('sigma', 'Gaussian core')]:
    for showfit in (True, False):
        fig, ax = plt.subplots(figsize=(8, 6))
        for (key, r), marker in zip(results.items(), markers):
            eb = ax.errorbar(e_gev, r[name], yerr=r[name + '_err'], fmt=marker, ms=7, label=key)
            if showfit:
                a, c = r['fit_' + name]
                ax.plot(xfit, resolution_function(xfit, a, c), color=eb[0].get_color(),
                        label=f'{a:.3f}/$\\sqrt{{E}}$ $\\oplus$ {c:.3f} mrad')
        ax.set_xscale('log')
        ax.grid(True, which='both', alpha=0.3)
        ax.set_xlabel('$E$ [GeV]')
        ax.set_ylabel(rf'$\sigma(\Delta\phi)$ [mrad], {label}')
        ax.set_title('cluster phi, no correction')
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(f'{plotDir}/phi_resolution_{name}_{"fit" if showfit else "nofit"}.pdf')
        plt.close(fig)

# bias vs energy
fig, ax = plt.subplots(figsize=(8, 6))
for (key, r), marker in zip(results.items(), markers):
    eb = ax.errorbar(e_gev, r['median'], yerr=r['median_err'], fmt=marker, ms=7, label=f'{key}, median')
    ax.errorbar(e_gev, r['mean'], yerr=r['mean_err'], fmt=marker, mfc='none', ms=7,
                color=eb[0].get_color(), label=f'{key}, Gaussian core mean')
ax.axhline(0, color='grey', lw=0.8)
ax.set_xscale('log')
ax.grid(True, which='both', alpha=0.3)
ax.set_xlabel('$E$ [GeV]')
ax.set_ylabel(r'bias of $\Delta\phi$ [mrad]')
ax.set_title('cluster phi, no correction')
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f'{plotDir}/phi_bias.pdf')
plt.close(fig)

# dphi distributions per energy
ncol = 4
nrow = int(np.ceil(len(energies)/ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(4.5*ncol, 3.6*nrow), squeeze=False)
for k, energy in enumerate(energies):
    ax = axs.flat[k]
    width = 4*max(r['q68'][k] for r in results.values())
    for key, r in results.items():
        ax.hist(r['dphi'][energy], bins=100, range=(-width, width), histtype='step', density=True,
                label=f'{key}: q68 = {r["q68"][k]:.3f}')
    ax.set_title(f'E = {energy/1000:g} GeV')
    ax.set_xlabel(r'$\phi_{cl} - \phi_{true}$ [mrad]')
    ax.set_yscale('log')
    ax.legend(fontsize=6)
fig.tight_layout()
fig.savefig(f'{plotDir}/phi_residuals.pdf')
plt.close(fig)

# results file (without the per-event values)
for r in results.values():
    del r['dphi']
with open(resultsFile, 'w') as f:
    json.dump({'energies': e_gev.tolist(), 'unit': 'mrad', 'phi_cell_width_mrad': 1e3*phiCellWidth,
               'results': results}, f, indent=2)
print()
print('Results written to', resultsFile)
print('Plots saved in', plotDir)
