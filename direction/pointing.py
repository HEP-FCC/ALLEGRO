#!/usr/bin/env python
# coding: utf-8

# Photon pointing without the origin constraint, from the per-layer
# barycentres of the cluster (shape parameters theta_EMB_layer_<L>,
# phi_EMB_layer_<L>, energy_fraction_EMB_layer_<L>), placed at the layer
# mid-radius r_L.
#
#  - (r, z): straight-line fit z_L = z0 + r_L cot(theta_axis), with
#    z_L = r_L / tan(theta_L): vertex z0 and axis direction theta_axis.
#  - (r, phi): phi_L = phi_axis + d0/r_L (small-angle form of a straight
#    line in the transverse plane at distance d0 from the beam line):
#    transverse impact parameter d0 and direction phi_axis.
#
# The samples have the vertex at the origin, so z0 and d0 measure the
# pointing resolution and any fake displacement (bias). Variants:
#  - layer weights: equal, energy fraction, or 1/sigma_L^2 with sigma_L the
#    spread of the residual of layer L w.r.t. the true line, per energy
#    (calibrated on the same MC sample);
#  - theta_L raw or corrected with the per-layer S-curve fit
#    (results/layer_scurve_<config>.json, evaluated from the JSON as in
#    AugmentClustersFCCee), if available;
#  - phi_L raw or with the per-layer bias (median of phi_L - phi_true per
#    layer and energy, from the same MC) subtracted.

import os
import json
import numpy as np
import uproot
import awkward as ak
import matplotlib.pyplot as plt

from scurve_common import (read_sample, nLayers, layer_mid_radii, mergedCellsTheta,
                           gridSizeTheta, position_in_cell, clusters, samples_dir, setting)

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
fitLayers = list(range(1, nLayers))   # layer 0 = presampler
minEnergyFraction = 0.01               # layers used in the fit
plotDir = 'plots/pointing/'
resultsFile = 'results/pointing.json'
# per-layer S-curve parametrisation of s-shape-layer-fit.py ({config} is replaced by the configuration)
layerScurveFile = setting('layerScurveFile', 'results/layer_scurve_{config}.json')


def wrap(dphi):
    return np.angle(np.exp(1j*dphi))

def half_width(v):
    return 0.5*np.diff(np.percentile(v, [16, 84]))[0]


def layer_scurve_correction(payload, theta, e_cl, layer):
    """theta_L,corr - theta_L from the per-layer S-curve fit JSON (0 if the
    layer is not corrected)."""
    entry = payload['layers'].get(str(layer))
    if entry is None:
        return np.zeros_like(theta)
    nodes = np.log(payload['model']['energy_nodes_GeV'])
    loge = np.clip(np.log(e_cl), nodes[0], nodes[-1])
    nu = position_in_cell(theta, entry['merged_cells'])

    def variable(name):
        value = np.ones_like(theta)
        for factor in name.split('*'):
            if factor.startswith('hat'):
                k = int(factor[3:])
                value = value*np.interp(loge, nodes, np.eye(len(nodes))[k])
            elif factor == 'abscos':
                value = value*np.abs(np.cos(theta))
            else:
                raise ValueError(f'unknown variable {factor}')
        return value

    r = np.zeros_like(theta)
    for term in entry['terms']:
        f = np.sin if term['function'] == 'sin' else np.cos
        amplitude = sum(c*variable(v) for v, c in zip(term['variables'], term['coefficients']))
        r += f(2*np.pi*term['harmonic']*nu)*amplitude
    return -entry['cell_width']*r


def weighted_line_fit(x, y, w):
    """Per-event weighted least squares y = a + b x over the layers
    (rows = events). Returns a, b; nan if fewer than 2 layers."""
    sw = w.sum(1)
    mx = (w*x).sum(1)/sw
    my = (w*y).sum(1)/sw
    sxx = (w*(x - mx[:, None])**2).sum(1)
    sxy = (w*(x - mx[:, None])*(y - my[:, None])).sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        b = np.where((w > 0).sum(1) >= 2, sxy/sxx, np.nan)
    return my - b*mx, b


def layer_sigma(res, used, nmin=200):
    """Spread (16-84% half width) of the residual of each layer."""
    s = np.full(res.shape[1], np.inf)
    for L in range(res.shape[1]):
        if used[:, L].sum() > nmin:
            s[L] = half_width(res[used[:, L], L])
    return s


os.makedirs(plotDir, exist_ok=True)
e_gev = np.array(energies)/1000.
results = {}
for config, label in configs.items():
    r_layer = layer_mid_radii(config)[fitLayers]
    jsonFile = layerScurveFile.format(config=config)
    scurve = json.load(open(jsonFile)) if os.path.exists(jsonFile) else None
    theta_variants = ['raw'] + (['S-curve corrected'] if scurve else [])
    weightings = ['equal', 'energy fraction', '1/sigma^2']
    res = {}
    for energy in energies:
        filename = f'{samplesDir}/paper_{config}/{sampleDir}/' + filePattern.format(energy)
        data, names = read_sample(filename)
        # true vertex of the photon (events with clusters, as in read_sample)
        with uproot.open(filename) as file:
            arr = file['events'].arrays([f'{clusters}/{clusters}.energy',
                                         'MCParticles/MCParticles.vertex.x',
                                         'MCParticles/MCParticles.vertex.y',
                                         'MCParticles/MCParticles.vertex.z'], library='ak')
        arr = arr[ak.num(arr[f'{clusters}/{clusters}.energy']) > 0]
        vx, vy, vz = (ak.to_numpy(arr[f'MCParticles/MCParticles.vertex.{c}'][:, 0]) for c in 'xyz')
        theta_true, phi_true, e_cl = data['theta_part'], data['phi_part'], data['e_cl']
        # true transverse impact parameter, same sign convention as the fit
        d0_true = vx*np.sin(phi_true) - vy*np.cos(phi_true)
        if energy == energies[0]:
            print(f'{config}: true vertex spread: x {np.std(vx):.3g}, y {np.std(vy):.3g}, z {np.std(vz):.3g} mm')

        sp = data['sp']
        f = np.stack([sp[:, names.index(f'energy_fraction_EMB_layer_{L}')] for L in fitLayers], 1)
        theta_L = np.stack([sp[:, names.index(f'theta_EMB_layer_{L}')] for L in fitLayers], 1)
        phi_L = np.stack([sp[:, names.index(f'phi_EMB_layer_{L}')] for L in fitLayers], 1)
        used = f > minEnergyFraction

        thetas = {'raw': theta_L}
        if scurve:
            thetas['S-curve corrected'] = theta_L + np.stack(
                [layer_scurve_correction(scurve, theta_L[:, i], e_cl, L)
                 for i, L in enumerate(fitLayers)], 1)

        # transverse plane: phi of each layer relative to the true phi, so
        # that the fit is free of the 2 pi wrap
        dphi_L = wrap(phi_L - phi_true[:, None])
        bias_phi = np.array([np.median(dphi_L[used[:, i], i]) if used[:, i].sum() > 100 else 0.
                             for i in range(len(fitLayers))])
        phis = {'raw': dphi_L, 'layer bias subtracted': dphi_L - bias_phi}

        out = {}
        for tv, th in thetas.items():
            z_L = r_layer/np.tan(th)
            z_res = z_L - (vz[:, None] + r_layer/np.tan(theta_true)[:, None])
            sig = layer_sigma(z_res, used)
            for wname in weightings:
                w = {'equal': np.ones_like(f), 'energy fraction': f,
                     '1/sigma^2': np.broadcast_to(1/sig**2, f.shape)}[wname]*used
                z0, slope = weighted_line_fit(np.broadcast_to(r_layer, f.shape), z_L, w)
                ok = np.isfinite(slope)
                dz0 = (z0 - vz)[ok]
                dth = 1e3*(np.arctan2(1., slope[ok]) - theta_true[ok])
                out[f'z: theta {tv}, w {wname}'] = dict(
                    eff=float(ok.mean()), z0_median=float(np.median(dz0)), z0_q68=float(half_width(dz0)),
                    theta_median=float(np.median(dth)), theta_q68=float(half_width(dth)))
        for pv, ph in phis.items():
            sig = layer_sigma(ph, used)
            for wname in weightings:
                w = {'equal': np.ones_like(f), 'energy fraction': f,
                     '1/sigma^2': np.broadcast_to(1/sig**2, f.shape)}[wname]*used
                a, d0 = weighted_line_fit(np.broadcast_to(1/r_layer, f.shape), ph, w)
                ok = np.isfinite(d0)
                dd0 = (d0 - d0_true)[ok]
                dph = 1e3*a[ok]
                out[f'phi: {pv}, w {wname}'] = dict(
                    eff=float(ok.mean()), d0_median=float(np.median(dd0)), d0_q68=float(half_width(dd0)),
                    phi_median=float(np.median(dph)), phi_q68=float(half_width(dph)))
        # reference: cluster theta and phi with the vertex at the origin (no correction)
        out['reference'] = dict(theta_q68=float(half_width(1e3*(data['theta_cl'] - theta_true))),
                                phi_q68=float(half_width(1e3*wrap(data['phi_cl'] - phi_true))))
        res[energy] = out
    results[config] = res

    print()
    print(f'== {label}: pointing from the per-layer barycentres (layers {fitLayers[0]}-{fitLayers[-1]}, '
          f'f_L > {minEnergyFraction})')
    print('   (r, z) fit: z0 - z0_true [mm] and theta_axis - theta_true [mrad], median / 16-84% half width')
    keys = [k for k in res[energies[0]] if k.startswith('z:')]
    print(f'{"E [GeV]":>8s} ' + ' '.join(f'{k[3:]:>36s}' for k in keys))
    for energy in energies:
        o = res[energy]
        print(f'{energy/1000:8g} ' + ' '.join(
            f'{o[k]["z0_median"]:+6.1f}/{o[k]["z0_q68"]:5.1f} {o[k]["theta_median"]:+6.1f}/{o[k]["theta_q68"]:5.1f}'.rjust(36)
            for k in keys))
    print('   (r, phi) fit: d0 - d0_true [mm] and phi_axis - phi_true [mrad], median / 16-84% half width')
    keys = [k for k in res[energies[0]] if k.startswith('phi:')]
    print(f'{"E [GeV]":>8s} ' + ' '.join(f'{k[5:]:>36s}' for k in keys))
    for energy in energies:
        o = res[energy]
        print(f'{energy/1000:8g} ' + ' '.join(
            f'{o[k]["d0_median"]:+6.1f}/{o[k]["d0_q68"]:5.1f} {o[k]["phi_median"]:+6.2f}/{o[k]["phi_q68"]:5.2f}'.rjust(36)
            for k in keys))
    print('   reference, cluster position with the vertex at the origin, q68 [mrad]: ' +
          ', '.join(f'{energy/1000:g} GeV theta {res[energy]["reference"]["theta_q68"]:.3f} '
                    f'phi {res[energy]["reference"]["phi_q68"]:.3f}' for energy in (energies[0], energies[-1])))

# plots: resolution of z0, theta_axis, d0 vs energy, best variants
fig, axs = plt.subplots(1, 3, figsize=(17, 5))
for (config, label), marker in zip(configs.items(), ['o', 's']):
    res = results[config]
    keys = [k for k in res[energies[0]] if k.startswith('z:') and '1/sigma' in k]
    for k in keys:
        axs[0].plot(e_gev, [res[e][k]['z0_q68'] for e in energies], marker + '-', label=f'{label}, {k[3:]}')
        axs[1].plot(e_gev, [res[e][k]['theta_q68'] for e in energies], marker + '-', label=f'{label}, {k[3:]}')
    for k in [k for k in res[energies[0]] if k.startswith('phi:') and '1/sigma' in k]:
        axs[2].plot(e_gev, [res[e][k]['d0_q68'] for e in energies], marker + '-', label=f'{label}, {k[5:]}')
for ax, ylabel in zip(axs, [r'$z_0$ resolution (q68) [mm]', r'$\theta_{axis}$ resolution (q68) [mrad]',
                            r'$d_0$ resolution (q68) [mm]']):
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('E [GeV]')
    ax.set_ylabel(ylabel)
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f'{plotDir}/pointing_resolution.pdf')
plt.close(fig)

with open(resultsFile, 'w') as fout:
    json.dump({'energies_GeV': e_gev.tolist(), 'fit_layers': fitLayers,
               'min_energy_fraction': minEnergyFraction, 'results': {
                   c: {str(e): v for e, v in r.items()} for c, r in results.items()}}, fout, indent=1)
print()
print('Results written to', resultsFile, '- plots in', plotDir)
