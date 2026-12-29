#!/usr/bin/env python
# coding: utf-8

# Bias of the azimuthal angle layer by layer, to understand the bias of the
# cluster phi. For each layer L and energy: median of phi_L - phi_true
# (phi_EMB_layer_<L>, linear energy-weighted barycentre of the layer), for
# clusters with enough energy in the layer. The cluster bias is compared to
# the prediction from the layers, phi_cl ~ sum_L w_L phi_L with
# w_L = f_L r_L / sum_K f_K r_K (as for theta, the mean over x, y weights
# each layer with its radius).

import os
import numpy as np
import matplotlib.pyplot as plt

from scurve_common import read_sample, nLayers, layer_mid_radii, samples_dir, setting

#-----------------
# overall settings
#-----------------
# folder containing the samples paper_<config>/ (default: fullsim/run, for ALLEGRO in
# fullsim/ALLEGRO and the script run from direction/); option --samples-dir
samplesDir = samples_dir('../../run')
configs = setting('configs', {'LArPb': 'LAr/Pb', 'LKrW': 'LKr/W'})
sampleDir = setting('sampleDir', 'clusters_for_angle')
energies = setting('energies', [1000, 5000, 10000, 20000, 30000, 50000, 75000, 100000])  # MeV
filePattern = 'reconstruction_energy_{}_thetaMinMax_40.0_140.0_particle_gamma.root'
minEnergyFraction = 0.02
plotDir = 'plots/phi/'


def wrap(dphi):
    return np.angle(np.exp(1j*dphi))


os.makedirs(plotDir, exist_ok=True)
e_gev = np.array(energies)/1000.
summary = {}
for config, label in configs.items():
    r_layer = layer_mid_radii(config)
    bias = np.full((len(energies), nLayers), np.nan)     # mrad
    frac_mean = np.zeros((len(energies), nLayers))
    cluster_bias = np.zeros(len(energies))
    predicted_bias = np.zeros(len(energies))
    for i, energy in enumerate(energies):
        data, names = read_sample(f'{samplesDir}/paper_{config}/{sampleDir}/'
                                  + filePattern.format(energy))
        sp = data['sp']
        f = np.stack([sp[:, names.index(f'energy_fraction_EMB_layer_{L}')] for L in range(nLayers)], axis=1)
        phi = np.stack([sp[:, names.index(f'phi_EMB_layer_{L}')] for L in range(nLayers)], axis=1)
        dphi_layer = 1e3*wrap(phi - data['phi_part'][:, None])
        for L in range(nLayers):
            sel = f[:, L] > minEnergyFraction
            if sel.sum() > 100:
                bias[i, L] = np.median(dphi_layer[sel, L])
        frac_mean[i] = f.mean(axis=0)
        # cluster bias and prediction from the layers
        cluster_bias[i] = np.median(1e3*wrap(data['phi_cl'] - data['phi_part']))
        w = f*r_layer
        w /= w.sum(axis=1, keepdims=True)
        pred = (w*np.where(f > 0, dphi_layer, 0.)).sum(axis=1)
        predicted_bias[i] = np.median(pred)
    summary[config] = (bias, frac_mean, cluster_bias, predicted_bias)

    print(f'== {label}: median of phi_layer - phi_true [mrad] (clusters with f_layer > {minEnergyFraction})')
    print(f'{"E [GeV]":>8s} ' + ' '.join(f'{"L" + str(L):>7s}' for L in range(nLayers)) +
          f' | {"cluster":>8s} {"from layers":>11s}')
    for i, e in enumerate(e_gev):
        print(f'{e:8g} ' + ' '.join(f'{b:+7.3f}' for b in bias[i]) +
              f' | {cluster_bias[i]:+8.3f} {predicted_bias[i]:+11.3f}')
    print(f'{"<f_L>":>8s} ' + ' '.join(f'{x:7.3f}' for x in frac_mean[-1]) + '   (at 100 GeV)')
    print(f'{"<f_L>":>8s} ' + ' '.join(f'{x:7.3f}' for x in frac_mean[0]) + '   (at 1 GeV)')

# plots: bias per layer, one line per energy; and bias vs energy per layer
fig, axs = plt.subplots(1, len(configs), figsize=(7*len(configs), 5), squeeze=False)
cmap = plt.get_cmap('viridis')
for ax, (config, label) in zip(axs.flat, configs.items()):
    bias = summary[config][0]
    for i, e in enumerate(e_gev):
        ax.plot(range(nLayers), bias[i], 'o-', ms=4, color=cmap(i/(len(e_gev) - 1)), label=f'{e:g} GeV')
    ax.axhline(0, color='grey', lw=0.8)
    ax.set_xlabel('layer')
    ax.set_ylabel(r'median($\phi_{layer} - \phi_{true}$) [mrad]')
    ax.set_title(f'{label}: phi bias per layer')
    ax.legend(fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(f'{plotDir}/phi_bias_per_layer.pdf')
plt.close(fig)

fig, axs = plt.subplots(1, len(configs), figsize=(7*len(configs), 5), squeeze=False)
for ax, (config, label) in zip(axs.flat, configs.items()):
    bias, frac_mean, cluster_bias, predicted_bias = summary[config]
    ax.plot(e_gev, cluster_bias, 'ko-', lw=2, label='cluster')
    ax.plot(e_gev, predicted_bias, 'k--', label=r'$\sum w_L \phi_L$')
    for L in range(nLayers):
        ax.plot(e_gev, bias[:, L], '.-', color=cmap(L/(nLayers - 1)), label=f'layer {L}')
    ax.axhline(0, color='grey', lw=0.8)
    ax.set_xscale('log')
    ax.set_xlabel('E [GeV]')
    ax.set_ylabel(r'median($\Delta\phi$) [mrad]')
    ax.set_title(f'{label}: phi bias vs energy')
    ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(f'{plotDir}/phi_bias_layers_vs_energy.pdf')
plt.close(fig)
print()
print('Plots saved in', plotDir)
