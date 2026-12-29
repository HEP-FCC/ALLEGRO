#!/usr/bin/env python
# coding: utf-8

# Effect of re-centring the sliding-window position window
# (recentrePositionWindow in CreateCaloClustersSlidingWindowFCCee) on the
# cluster theta and energy: for each energy of the evaluation sample, the
# raw (uncorrected) residual theta_cl - theta_true and the S-curve, and the
# energy response E_cl/E_true (resolution, tails, per-event change), from
# the reconstruction without and with re-centring of the same simulated
# events.

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

from scurve_common import cellWidth, position_in_cell, read_sample, samples_dir, setting

#-----------------
# overall settings
#-----------------
# folder containing the samples paper_<config>/ (default: fullsim/run, for ALLEGRO in
# fullsim/ALLEGRO and the script run from direction/); option --samples-dir
samplesDir = samples_dir('../../run')
config = setting('config', 'LArPb')
runDir = os.path.join(samplesDir, f'paper_{config}/')
# the first sample is the reference for the per-event comparisons; samples
# whose directory does not exist are skipped
samples = setting('samples', [
    ('standard', 'clusters_for_angle'),
    ('re-centred', 'clusters_for_angle_recentered'),
    ('re-centred theta', 'clusters_for_angle_recentered_theta'),
])
samples = [(name, runDir + d + '/') for name, d in samples]
samples = [(name, d) for name, d in samples if os.path.isdir(d)]
energies = setting('energies', [300, 500, 1000, 5000, 10000, 20000, 30000, 50000, 75000, 100000])  # MeV
filePattern = 'reconstruction_energy_{}_thetaMinMax_40.0_140.0_particle_gamma.root'

# residual histograms: range in cell widths, per energy
residualRange = {300: 1.0, 500: 1.0, 1000: 0.8, 5000: 0.5}
defaultResidualRange = 0.3
nbinsResidual = 100
# S-curve profile
nbinsNu = 25
maxResidual = 1.0

plotDir = 'plots/' + config + '/recentring/'


# ============================================================
# Helper functions
# ============================================================

def scurve(theta, theta_true):
    """Bin centres and mean residual in bins of nu (cell width units)."""
    res = (theta - theta_true)/cellWidth
    nu = position_in_cell(theta, 4)
    sel = np.abs(res) < maxResidual
    edges = np.linspace(-0.5, 0.5, nbinsNu + 1)
    idx = np.clip(np.digitize(nu[sel], edges) - 1, 0, nbinsNu - 1)
    mean = (np.bincount(idx, weights=res[sel], minlength=nbinsNu) /
            np.bincount(idx, minlength=nbinsNu))
    return 0.5*(edges[:-1] + edges[1:]), mean

def half_width(values):
    return 0.5*np.diff(np.percentile(values, [16, 84]))[0]

def gaussian(x, norm, mu, sigma):
    return norm*np.exp(-0.5*((x - mu)/sigma)**2)

def core_sigma(values, nsigma=2.5, iterations=3):
    """Gaussian core, fitted iteratively in mu +/- nsigma*sigma."""
    mu = np.median(values)
    sigma = half_width(values)
    for _ in range(iterations):
        counts, edges = np.histogram(values, bins=60,
                                     range=(mu - nsigma*sigma, mu + nsigma*sigma))
        x = 0.5*(edges[:-1] + edges[1:])
        popt, _ = curve_fit(gaussian, x, counts, p0=[counts.max(), mu, sigma],
                            sigma=np.sqrt(np.maximum(counts, 1)))
        mu, sigma = popt[1], abs(popt[2])
    return mu, sigma


#======================================================
# Read and plot
#======================================================

os.makedirs(plotDir, exist_ok=True)

ncol = 5
nrow = int(np.ceil(len(energies)/ncol))
fig_res, axs_res = plt.subplots(nrow, ncol, figsize=(4*ncol, 3.6*nrow), squeeze=False)
fig_s, axs_s = plt.subplots(nrow, ncol, figsize=(4*ncol, 3.6*nrow), squeeze=False)
summary = {name: [] for name, _ in samples}
loaded = {}

print(f'{"E [GeV]":>8s} ' + ' '.join(f'{name + " median/q68/RMS":>34s}' for name, _ in samples))
for k, energy in enumerate(energies):
    ax_res = axs_res.flat[k]
    ax_s = axs_s.flat[k]
    xmax = residualRange.get(energy, defaultResidualRange)
    row = f'{energy/1000:8g} '
    for name, directory in samples:
        data, _ = read_sample(directory + filePattern.format(energy))
        loaded[(name, energy)] = data
        res = (data['theta_cl'] - data['theta_part'])/cellWidth
        q68 = half_width(res)
        summary[name].append(q68)
        row += f'   {np.median(res):+9.4f} {q68:9.4f} {np.std(res):9.4f}'
        ax_res.hist(res, bins=nbinsResidual, range=(-xmax, xmax), histtype='step',
                    density=True, label=f'{name}: q68 = {q68:.3f}')
        x, mean = scurve(data['theta_cl'], data['theta_part'])
        ax_s.plot(x, mean, 'o-', ms=3, label=name)
    print(row)
    ax_res.set_title(f'{config}, E = {energy/1000:g} GeV')
    ax_res.set_xlabel(r'$(\theta_{cl}-\theta_{true})$ / cell width')
    ax_res.set_ylabel('normalised entries')
    ax_res.legend(fontsize=7)
    ax_s.axhline(0, color='grey', lw=0.5)
    ax_s.axvline(0, color='grey', lw=0.5)
    ax_s.set_title(f'{config}, E = {energy/1000:g} GeV')
    ax_s.set_xlabel(r'$\nu$ (cluster, cell width units)')
    ax_s.set_ylabel(r'$\langle\theta_{cl}-\theta_{true}\rangle$ / cell width')
    ax_s.legend(fontsize=7)
for ax in list(axs_res.flat[len(energies):]) + list(axs_s.flat[len(energies):]):
    ax.axis('off')
fig_res.tight_layout()
fig_res.savefig(f'{plotDir}/residual_standard_vs_recentred.pdf')
plt.close(fig_res)
fig_s.tight_layout()
fig_s.savefig(f'{plotDir}/scurve_standard_vs_recentred.pdf')
plt.close(fig_s)

# raw residual width vs energy
fig, (ax, axr) = plt.subplots(2, 1, figsize=(7, 7), sharex=True,
                              gridspec_kw={'height_ratios': [2, 1]})
e_gev = np.array(energies)/1000.
for name, _ in samples:
    ax.plot(e_gev, summary[name], 'o-', label=name)
ref = np.array(summary[samples[0][0]])
for name, _ in samples[1:]:
    axr.plot(e_gev, np.array(summary[name])/ref, 'o-', label=name)
axr.axhline(1, color='grey', lw=0.5)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_ylabel('raw residual, 16-84% half width [cell width]')
ax.set_title(f'{config}: cluster theta - true theta, no correction')
ax.legend()
axr.set_xlabel('E [GeV]')
axr.set_ylabel(f'ratio to {samples[0][0]}')
fig.tight_layout()
fig.savefig(f'{plotDir}/residual_width_vs_energy.pdf')
plt.close(fig)



#======================================================
# Cluster energy
#======================================================

print()
print('Energy response E_cl/E_true: median, mean, Gaussian core mu/sigma, q68,')
print('fraction below 0.9 and 0.8; per-event change for the same events')
ref_name = samples[0][0]
fig_e, axs_e = plt.subplots(nrow, ncol, figsize=(4*ncol, 3.6*nrow), squeeze=False)
energy_summary = {name: {'mu': [], 'sigma': [], 'q68': []} for name, _ in samples}
for k, energy in enumerate(energies):
    ax = axs_e.flat[k]
    print(f'E = {energy/1000:g} GeV')
    for name, _ in samples:
        data = loaded[(name, energy)]
        resp = data['e_cl']/data['p_part']
        mu, sigma = core_sigma(resp)
        q68 = half_width(resp)
        for key, value in [('mu', mu), ('sigma', sigma), ('q68', q68)]:
            energy_summary[name][key].append(value)
        print(f'  {name:11s} median {np.median(resp):.4f}  mean {np.mean(resp):.4f}  '
              f'core mu {mu:.4f} sigma {sigma:.4f}  q68 {q68:.4f}  '
              f'<0.9: {np.mean(resp < 0.9):.4f}  <0.8: {np.mean(resp < 0.8):.4f}')
        ax.hist(resp, bins=100, range=(0.5, 1.2), histtype='step', density=True,
                label=f'{name}: q68 = {q68:.4f}')
    # per-event change with respect to the reference, same events
    old = loaded[(ref_name, energy)]
    for name, _ in samples[1:]:
        new = loaded[(name, energy)]
        # match the events by the true theta (identical in the two
        # reconstructions of the same simulated events); events without
        # clusters in either of them are dropped
        _, i_old, i_new = np.intersect1d(old['theta_part'], new['theta_part'],
                                         assume_unique=False, return_indices=True)
        de = new['e_cl'][i_new]/old['e_cl'][i_old] - 1
        print(f'  per-event dE/E, {name} ({len(i_old)} events): mean {de.mean():+.2e}, '
              f'|dE/E| > 1e-3: {np.mean(np.abs(de) > 1e-3):.4f}, '
              f'> 1e-2: {np.mean(np.abs(de) > 1e-2):.4f}, > 0.1: {np.mean(np.abs(de) > 0.1):.4f}')
    ax.set_yscale('log')
    ax.set_title(f'{config}, E = {energy/1000:g} GeV')
    ax.set_xlabel(r'$E_{cl}/E_{true}$')
    ax.set_ylabel('normalised entries')
    ax.legend(fontsize=7)
for ax in axs_e.flat[len(energies):]:
    ax.axis('off')
fig_e.tight_layout()
fig_e.savefig(f'{plotDir}/energy_response_standard_vs_recentred.pdf')
plt.close(fig_e)

fig, (ax_mu, ax_sig) = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
for name, _ in samples:
    ax_mu.plot(e_gev, energy_summary[name]['mu'], 'o-', label=name)
    ax_sig.plot(e_gev, energy_summary[name]['q68'], 'o-', label=f'{name}, q68')
    ax_sig.plot(e_gev, energy_summary[name]['sigma'], 's--', label=f'{name}, Gaussian core')
ax_mu.set_ylabel(r'$E_{cl}/E_{true}$, Gaussian core mean')
ax_mu.set_title(f'{config}: cluster energy, standard vs re-centred')
ax_mu.legend()
ax_sig.set_xscale('log')
ax_sig.set_yscale('log')
ax_sig.set_xlabel('E [GeV]')
ax_sig.set_ylabel(r'$E_{cl}/E_{true}$ resolution')
ax_sig.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f'{plotDir}/energy_response_vs_energy.pdf')
plt.close(fig)

print()
print('Plots saved in', plotDir)
