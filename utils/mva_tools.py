# -------------------------------------------------------------------------------------------
#
# mva_tools.py
#
# Functions shared by the scripts that train and evaluate the MVA calibration of the clusters (mva_cluster_calibrations)
# and the photon ID (pi0_photon_identification):
#   - names of the shape parameters of a cluster collection, from the metadata of a file (getMetaData.sh)
#   - true energy and direction of the particle of the gun
#   - energy resolution: fit functions, Gaussian fit of the response E_cl/E_true - 1 at a fixed energy, fit of the
#     resolution vs energy
#   - efficiencies and results written to JSON
#
# The scripts import it with (from their directory, e.g. ../utils for mva_cluster_calibrations):
#   sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils'))
#   import mva_tools
#
# Author: Giovanni Marchiori (giovanni.marchiori@cern.ch)
#
# -------------------------------------------------------------------------------------------

import os
import subprocess
from math import sqrt

import numpy as np

# -------------------------------------------------------------------------------------------
# metadata


def read_shape_parameter_names(filename, collection, verbose=False):
    """Names of the shape parameters of a cluster collection, stored in the metadata of a file, in the order of the
    shape parameters of the clusters. Read with getMetaData.sh, in the Key4hep environment (podio)"""
    if verbose:
        print('Reading metadata in file', filename)
    output = subprocess.check_output([os.path.join(os.path.dirname(os.path.abspath(__file__)), 'getMetaData.sh'),
                                      filename, collection], shell=False)
    return [line.split()[1] for line in output.decode().splitlines() if len(line.split()) > 1]


# -------------------------------------------------------------------------------------------
# truth

# branches of the MC particles needed by true_energies()
MC_BRANCHES = ['MCParticles/MCParticles.generatorStatus', 'MCParticles/MCParticles.momentum.x',
               'MCParticles/MCParticles.momentum.y', 'MCParticles/MCParticles.momentum.z',
               'MCParticles/MCParticles.mass']


def true_kinematics(arr):
    """Energy (GeV), theta and phi (rad) of the particle of the gun, i.e. the first generated particle (generator
    status 1), in each event of the arrays read with uproot (library='np') from the branches MC_BRANCHES"""
    status = arr['MCParticles/MCParticles.generatorStatus']
    px, py, pz = (arr[f'MCParticles/MCParticles.momentum.{c}'] for c in 'xyz')
    mass = arr['MCParticles/MCParticles.mass']
    energies, thetas, phis = np.zeros(len(status)), np.zeros(len(status)), np.zeros(len(status))
    for i in range(len(status)):
        ip = int(np.argmax(status[i] == 1)) if len(status[i]) else 0
        energies[i] = np.sqrt(px[i][ip]**2 + py[i][ip]**2 + pz[i][ip]**2 + mass[i][ip]**2)
        thetas[i] = np.arctan2(np.hypot(px[i][ip], py[i][ip]), pz[i][ip])
        phis[i] = np.arctan2(py[i][ip], px[i][ip])
    return energies, thetas, phis


def true_energies(arr):
    """Energy (GeV) of the particle of the gun in each event (see true_kinematics)"""
    return true_kinematics(arr)[0]


# -------------------------------------------------------------------------------------------
# energy resolution
#
# resolution (%) vs energy E (GeV): a = noise term (in units of 10 MeV, i.e. a/E in % with E in GeV), b = stochastic
# term (%), c = constant term (%)


def resol_curve(x, a, b, c):
    return np.sqrt(c * c + b * b / x + a * a / (x * x))


def resol_curve_no_noise(x, b, c):
    return resol_curve(x, 0.0, b, c)


def resol_curve_vs_invsqrtE(x, a, b, c):
    """resolution vs x = 1/sqrt(E)"""
    return np.sqrt(c * c + b * b * x * x + a * a * x * x * x * x)


def resol_curve_vs_invsqrtE_no_noise(x, b, c):
    return resol_curve_vs_invsqrtE(x, 0.0, b, c)


def gauss(x, a, b, c):
    """Gaussian with integral a, mean b and standard deviation c"""
    return (a / (sqrt(2 * np.pi) * c)) * np.exp(-0.5 * ((x - b) / c)**2)


def response_fit_range(egev, nsigma=5, nbins=100):
    """Range and bins of the fit of E_cl/E_true - 1 at energy egev (GeV): nsigma times a rough resolution
    (10%/E + 2%) around 0"""
    res = sqrt(0.1 * 0.1 / egev / egev + 0.02 * 0.02)
    return -nsigma * res, nsigma * res, nbins


def angle_fit_range(delta, nsigma=5, nbins=100):
    """Range and bins of the fit of the difference delta between the reconstructed and the true angle: nsigma times
    a robust estimate of the resolution (1.4826 times the median absolute deviation) around the median"""
    med = np.median(delta)
    res = 1.4826 * np.median(np.abs(delta - med))
    if res <= 0:
        res = np.std(delta) if np.std(delta) > 0 else 1e-3
    return med - nsigma * res, med + nsigma * res, nbins


def fit_response(de_over_e, xmin, xmax, nbins, ax=None, label=None, color=None):
    """Histogram of de_over_e = E_cl/E_true - 1 in [xmin, xmax] (drawn in ax, if given) and fit with a Gaussian whose
    integral is fixed to the number of clusters (so that the tails outside the range lower the fitted peak).
    Returns a dict with mean, standard deviation (and their uncertainties) of the fit, the response (%), the resolution
    sigma/(1+mu) (%) and its uncertainty, and the mean and standard deviation of the distribution"""
    from scipy import optimize as opt
    from scipy.stats import norm
    x = np.linspace(xmin, xmax, nbins + 1)
    if ax is not None:
        counts, edges, _ = ax.hist(de_over_e, bins=x, label=label, alpha=0.5, range=(xmin, xmax), color=color)
    else:
        counts, edges = np.histogram(de_over_e, bins=x, range=(xmin, xmax))
    centers = 0.5 * (edges[1:] + edges[:-1])
    (mu0, sigma0) = norm.fit(de_over_e)
    a = len(de_over_e) * (xmax - xmin) / nbins
    pars, pcov = opt.curve_fit(lambda x, m, sig: gauss(x, a, m, sig), centers, counts, p0=(mu0, sigma0))
    perr = np.sqrt(np.diag(pcov))
    mu, sigma = pars[0], abs(pars[1])
    if ax is not None:
        ax.plot(centers, a * norm.pdf(centers, mu, sigma), color=color)
    mean, std = np.mean(de_over_e), np.std(de_over_e)
    n = len(de_over_e)
    return dict(mu=mu, mu_err=perr[0], sigma=sigma, sigma_err=perr[1],
                response=mu * 100, resolution=sigma * 100 / (1 + mu), resolution_err=perr[1] * 100 / (1 + mu),
                mean=mean, mean_err=std / sqrt(n), std=std, std_err=std / sqrt(2 * n - 2))


def fit_resolution(energies_in_gev, resolutions, errors, noise=True, vs_invsqrtE=False):
    """Fit of the resolutions (%) vs energy (GeV), or vs 1/sqrt(E) with vs_invsqrtE, with the noise term (parameters
    a, b, c) or without it (b, c). Returns the absolute values of the parameters and their uncertainties"""
    from scipy import optimize as opt
    if vs_invsqrtE:
        f, p0 = (resol_curve_vs_invsqrtE, (0.07, 10, 1)) if noise else (resol_curve_vs_invsqrtE_no_noise, (10, 1))
    else:
        f, p0 = (resol_curve, (0.1, 7.7, 0.2)) if noise else (resol_curve_no_noise, (7.7, 0.2))
    popts, pcov = opt.curve_fit(f, energies_in_gev, resolutions, sigma=errors, p0=p0)
    return np.abs(popts), np.sqrt(np.diag(pcov))


# -------------------------------------------------------------------------------------------
# efficiencies and results


def efficiency(passed, total):
    """efficiency and its binomial uncertainty"""
    if total == 0:
        return float('nan'), float('nan')
    eff = passed / total
    return eff, np.sqrt(eff * (1 - eff) / total)


def finite(obj):
    """obj (dicts, lists, numbers) with the values that are not finite (e.g. of empty intervals) as None and the numpy
    numbers as Python numbers, to be written as valid JSON"""
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return finite(obj.tolist())
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer):
        return int(obj)
    return obj
