#!/usr/bin/env python
# coding: utf-8

#-------------------------
# import needed libraries
#-------------------------
import os
import copy
import json
import uproot
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
import torch.optim as optim
import tqdm
from sklearn.model_selection import train_test_split
from math import sqrt, atan2, acos, exp
from scipy.interpolate import splrep, BSpline, CubicSpline, RegularGridInterpolator, PchipInterpolator, PPoly
from scipy.optimize import curve_fit
import hist
import iminuit.cost
import torch
import platform

from scurve_common import samples_dir, setting

#-----------------
# overall settings
#-----------------
# Seed for the train/test split and the NN initialization. The target
# variance is dominated by a small number of extreme outliers, so an
# unseeded split moves the spline baseline and the raw RMS by a few
# percent between runs - enough to swamp small A/B differences.
randomSeed = setting('randomSeed', 42)
debug = False
# plots are only written to files unless debugging: no windows even if a
# display is available
if not debug:
    plt.switch_backend('Agg')
# folder containing the samples paper_<config>/ (default: fullsim/run, for ALLEGRO in
# fullsim/ALLEGRO and the script run from direction/); option --samples-dir
samplesDir = samples_dir('../../run')
config = setting('config', 'LKrW')
useNN = setting('useNN', True)
# Angle to correct: 'theta' (S-curve in theta, the reference) or 'phi'.
# For phi the residual is phi_cl - phi_true wrapped to (-pi, pi], in units
# of the phi cell width (2 pi/768), nu is the position in the phi tower
# grid (which closes on 2 pi, so nu is continuous across phi = +-pi), and
# the per-layer NN inputs are the phi offsets of the layer barycentres
# with respect to the cluster ('dphi_L<i>'). Models, results and plots get
# the suffix '_phi'.
correctionTarget = setting('correctionTarget', 'theta')
targetSuffix = '' if correctionTarget == 'theta' else '_' + correctionTarget

doTraining = setting('doTraining', False)
showTrainingProgress = setting('showTrainingProgress', False)
exportModels = setting('exportModels', True)  # write models to disk after training
doEvaluation = setting('doEvaluation', True)
loadModels = setting('loadModels', True)  # read models for evaluation from disk instead of training
# With doTraining = True, trainNN = False loads the NN from modelFile instead
# of training it, e.g. to remake the training-sample plots of an existing
# model without changing it (the splines are always rebuilt, deterministically).
trainNN = setting('trainNN', True)
# Set doTraining = False, loadModels = True to skip the training sample
# entirely and evaluate pre-trained corrections on the discrete samples.

# Optional tag appended to the model, results and plot names, so that an
# experiment (e.g. different NN inputs) does not overwrite the reference
# corrections. '' for the reference.
runTag = setting('runTag', '')
tagSuffix = ('_' + runTag) if runTag else ''

# Model persistence.
modelDir = 'models/'
splineFile = modelDir + 'corrections_splines_' + config + targetSuffix + tagSuffix + '.json'
modelFile = modelDir + 'correction_nn_' + config + targetSuffix + tagSuffix + '.pt'
onnxFile = modelDir + 'correction_nn_' + config + targetSuffix + tagSuffix + '.onnx'

# Angular resolution fit results, for cross-detector comparison plots
# made with plot_paper.py.
if config == "LArPb":
    detectorLabel = 'LAr/Pb'
    resultsFile = 'results/angular_resolution_LArPb' + targetSuffix + tagSuffix + '.json'
elif config == "LKrW":
    detectorLabel = 'LKr/W'
    resultsFile = 'results/angular_resolution_LKrW' + targetSuffix + tagSuffix + '.json'
else:
    print("Invalid config:", config)
    exit(0)

# cell theta granularity and offset
# see https://github.com/key4hep/k4geo/blob/173859980dfd8fc7a91a49f1f6db29ef6862f50f/FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ECalBarrel_thetamodulemerged.xml#L86
cellWidth = 0.009817477 # this is the width in theta of the merged cells of all layers but layer 1, which is 4 fine cells
cellOffset = 0.5902785 # center of fine cell 0
# cell edge of big cell 0:
# In DD4hep binToPosition(bin) =
# bin*gridSize + offset, so offset_theta is the CENTRE of fine cell 0
# (gridSize = cellWidth/4), and FCCSWGridModuleThetaMerged_k4geo merges
# fine cells 4n..4n+3. The merged-cell edges are therefore at
# cellOffset - gridSize/2 + n*cellWidth = cellOffset - cellWidth/8 + n*cellWidth
cellEdgeOffset = cellOffset - cellWidth/8

# Theta merging per ECAL barrel layer (mergedCells_Theta in the XML): layer
# 1 (strips) has cells 4 times narrower than cellWidth.
layerMergedCells = [4, 1, 4, 4, 4, 4, 4, 4, 4, 4, 4]
nLayers = len(layerMergedCells)
# Stored with the saved corrections and checked when loading them, since
# nu (and so every correction) depends on where the cell edges are.
cellGeometry = {
    'cellWidth': cellWidth,
    'cellOffset': cellOffset,
    'cellEdgeOffset': cellEdgeOffset,
}

# phi cells (2 merged modules) and towers of the sliding-window clustering
# (CaloTowerToolFCCee) have the same width; the tower grid starts at -pi
phiCellWidth = 2*np.pi/768
if correctionTarget == 'theta':
    residualUnit = cellWidth   # residuals and corrections in units of the cell width
    angleSymbol = r'\theta'
elif correctionTarget == 'phi':
    residualUnit = phiCellWidth
    angleSymbol = r'\phi'
    cellGeometry = dict(cellGeometry, correctionTarget='phi', phiCellWidth=phiCellWidth)
else:
    print("Invalid correctionTarget:", correctionTarget)
    exit(0)
# Fit windows of the residuals (set in units of the theta cell width):
# the uncorrected phi residual is ~1.5 times wider in units of its cell.
fitRangeScale = 1.0 if correctionTarget == 'theta' else 2.0

# spline settings
interpolation_method = 'spline'  # note: periodicspline does not work
spline_smoothing = 0.0003

# Gaussian core fits.
# The residual distributions have long non-Gaussian tails, which drag a
# single Gaussian wider and lower than the peak. Refitting inside
# mu +/- fitCoreNsigma*sigma, taken from the previous iteration,
# converges onto the core without needing a window tuned per energy.
# Set fitCoreNsigma = None to fit the full range instead.
# NOTE: the fitted sigma depends on fitCoreNsigma, so it must be kept
# identical across methods and detectors that are compared, and quoted.
fitCoreNsigma = 2.5
fitCoreIterations = 3

# Second resolution estimator, free of any shape assumption: half of the
# range between the 16% and 84% quantiles of the corrected residual (equal
# to sigma for a Gaussian). Its uncertainty is estimated with bootstrap.
q68Bootstrap = 100

# Photon interactions upstream of the calorimeter degrade the energy and
# change the direction. This cut removes those events, but it uses MC
# truth, so it defines a cleaner sample rather than something reproducible
# on data. Applied to both the training and the evaluation samples.
#
# The window is energyMatchNsigma times the expected energy resolution
#     sigma_E/E = stochastic/sqrt(E) (+) constant      (E in GeV)
# evaluated at the true energy, rather than a fixed fraction, so that
# the selection efficiency stays roughly constant with energy. A fixed
# fraction would be many sigma wide at high energy and around one sigma
# at low energy, which would distort the resolution-versus-energy curve.
applyEnergyMatchCut = setting('applyEnergyMatchCut', False)
energyMatchNsigma = setting('energyMatchNsigma', 3.0)
if config=="LKrW":
    energyResolutionStochastic = 0.06  # LKrW
elif config == "LArPb":
    energyResolutionStochastic = 0.08  # LArPb
energyResolutionConstant = 0.005

# NN settings
# Input features. Comment entries in/out to test their impact.
#   'nu_sincos' : sin/cos(2*pi*nu). Constrains the correction to satisfy
#                 S(-0.5) = S(+0.5), i.e. to be continuous across the cell
#                 boundary - the same assumption as the periodic extension
#                 used when building the splines.
#   'nu'        : raw nu instead, leaving that continuity unconstrained
#   'logE'      : log of the cluster energy
#   'r_cl'      : cluster radius = shower depth + calorimeter inner radius
#   'theta_cl'  : cluster polar angle (incidence angle)
#   'nu_sincos_L<i>' : sin/cos(2*pi*nu_i), nu_i = position of the theta
#                 barycentre of layer i inside a cell of that layer (shape
#                 parameter theta_EMB_layer_<i>); 0 if the layer is empty
#   'efrac_L<i>' : fraction of the cluster energy in layer i
#   'dphi_L<i>'  : phi_L - phi_cl (wrapped), in units of the phi cell width,
#                 phi_L = phi barycentre of layer i (shape parameter
#                 phi_EMB_layer_<i>, always linear weights); 0 if empty
# The per-layer inputs require LINEAR per-layer weights in
# AugmentClustersFCCee (thetaRecalcWeights = [-1]*11) in both the training
# and the evaluation samples, see linearLayerWeights.
nn_features = ['nu_sincos', 'logE', 'r_cl', 'theta_cl']
if correctionTarget == 'phi':
    # the cluster inputs alone give almost nothing for phi, the gain comes
    # from the per-layer offsets (depth-dependent bias of each layer and
    # truncation of the shower by the position window)
    nn_features = nn_features + [f'dphi_L{i}' for i in range(nLayers)] + \
                  [f'efrac_L{i}' for i in range(nLayers)]
# e.g. to add layers 1-7:
# nn_features += [f'nu_sincos_L{i}' for i in range(1, 8)] + \
#                [f'efrac_L{i}' for i in range(1, 8)]
# (on the command line, the whole list: --set "nn_features=[...]")
nn_features = setting('nn_features', nn_features)
# Samples reconstructed with linear per-layer theta weights
linearLayerWeights = {'LArPb': True, 'LKrW': True}
if (any(f.endswith(tuple(f'_L{i}' for i in range(nLayers))) for f in nn_features)
        and not linearLayerWeights[config]):
    print(f'Per-layer NN inputs need linear per-layer weights, not available for {config}')
    exit(0)
learningRate = setting('learningRate', 0.001)
# Network size and regularisation: hidden layer widths, dropout probability
# after each hidden layer, and decoupled weight decay (AdamW; 0 = Adam)
nn_hidden = setting('nn_hidden', [64, 64])
nn_dropout = 0.0
if correctionTarget == 'phi':
    # -1..-3% on the phi resolution (LArPb, 2026-10-24); larger nets, weight
    # decay and log E weights gave nothing more or were worse
    nn_dropout = 0.1
nn_dropout = setting('nn_dropout', nn_dropout)
weight_decay = setting('weight_decay', 0.0)
# Event weights in the NN loss as a function of the TRUE energy (MC, used
# only to define the training objective): w = (<n>/n(log E))^logEWeightPower,
# n(log E) = training events in the log E bin of the event. 0 = no weights,
# 1 = flat in log E (the continuous sample is ~uniform in E, so few events
# at low energy). Weights clipped at maxEventWeight and normalised to mean 1.
logEWeightPower = setting('logEWeightPower', 0.0)
logEWeightBins = 30
maxEventWeight = 50.0
loss_type = setting('loss_type', 'huber')  # 'mse', 'mae' or 'huber'
# Huber transition between the quadratic core and the linear tails, in
# units of cell width: set it to roughly the core angular resolution so
# that unpredictable outliers stop dominating the gradient.
huber_delta = setting('huber_delta', 0.05)
if correctionTarget == 'phi':
    huber_delta *= cellWidth/phiCellWidth   # same delta in mrad
n_epochs = setting('n_epochs', 200)  # number of epochs to run
batch_size = setting('batch_size', 512)  # size of each batch
lr_schedule_factor = 0.5    # LR reduction applied on plateau
lr_schedule_patience = 10   # epochs without improvement before reducing LR

# input files
treeName = 'events'
clusters = 'AugmentedEMBCaloClusters'

# relative to samplesDir
if config == "LKrW":
    trainingDir = 'paper_LKrW/training_reconstruction_big2/'
    evaluationDir= 'paper_LKrW/clusters_for_angle/'
elif config == "LArPb":
    trainingDir = 'paper_LArPb/training_reconstruction_big/'
    evaluationDir= 'paper_LArPb/clusters_for_angle/'

# Optional variant of the reconstructed samples, appended to the training
# and evaluation directory names: e.g. 'recentered' for the samples
# reconstructed with recentrePositionWindow = True in the sliding-window
# clustering. '' for the standard samples.
sampleTag = setting('sampleTag', '')
# High-energy extension: train on the 0.1-200 GeV sample (the 0.1-105 GeV one
# merged with a 105-200 GeV one of the same density per GeV,
# training_reconstruction_0to200[_<sampleTag>], made by
# fullsim/run/angle_highE_production.sh) and evaluate also at 135 and 180 GeV.
# Use it with its own runTag.
highEnergy = setting('highEnergy', False)
if highEnergy:
    trainingDir = trainingDir.rsplit('training_reconstruction', 1)[0] + 'training_reconstruction_0to200/'
if sampleTag:
    trainingDir = trainingDir.rstrip('/') + '_' + sampleTag + '/'
    evaluationDir = evaluationDir.rstrip('/') + '_' + sampleTag + '/'

trainingFile = 'production_reconstruction_particle_gamma.root'
evaluationFiles = {
    # 0.3 : "reconstruction_energy_300_thetaMinMax_40.0_140.0_particle_gamma.root",
    # 0.5 : "reconstruction_energy_500_thetaMinMax_40.0_140.0_particle_gamma.root",
    1.0 : "reconstruction_energy_1000_thetaMinMax_40.0_140.0_particle_gamma.root",
    5.0 : "reconstruction_energy_5000_thetaMinMax_40.0_140.0_particle_gamma.root",
    10. : "reconstruction_energy_10000_thetaMinMax_40.0_140.0_particle_gamma.root",
    20. : "reconstruction_energy_20000_thetaMinMax_40.0_140.0_particle_gamma.root",
    30. : "reconstruction_energy_30000_thetaMinMax_40.0_140.0_particle_gamma.root",
    50. : "reconstruction_energy_50000_thetaMinMax_40.0_140.0_particle_gamma.root",
    75. : "reconstruction_energy_75000_thetaMinMax_40.0_140.0_particle_gamma.root",
    100. : "reconstruction_energy_100000_thetaMinMax_40.0_140.0_particle_gamma.root",
}
if highEnergy:
    evaluationFiles[135.] = "reconstruction_energy_135000_thetaMinMax_40.0_140.0_particle_gamma.root"
    evaluationFiles[180.] = "reconstruction_energy_180000_thetaMinMax_40.0_140.0_particle_gamma.root"

plotDir = 'plots/' + config + targetSuffix + tagSuffix + '/'
os.makedirs(plotDir, exist_ok=True)

# set to False on mac M-series otherwise code aborts on model(X_batch) evaluation with message
# /AppleInternal/Library/BuildRoots/8e85887f-758c-11ee-a904-2a65a1af8551/Library/Caches/com.apple.xbs/Sources/MetalPerformanceShaders/MPSCore/Types/MPSNDArray.mm:84: failed assertion `[MPSNDArrayDescriptor sliceDimension:withSubrange:] error: subRange.start (8192) is not less than length of dimension[1] (10)'
useGPU = setting('useGPU', True)
# TODO: use CPU for evaluation, GPU for training

#------------------
# set target device
#------------------
hasCuda = torch.cuda.is_available()
hasMps = torch.backends.mps.is_built()

device = "cpu"
if useGPU:
    device = "mps" if hasMps else "cuda" if hasCuda else "cpu"

print(f"Python Platform: {platform.platform()}") #Python Platform: macOS-13.3.1-arm64-arm-64bit
print(f"PyTorch Version: {torch.__version__}") #PyTsorch Version: 2.0.1

print("CUDA GPU is", "AVAILABLE" if hasCuda else "NOT AVAILABLE") #GPU is NOT AVAILABLE
print("MPS GPU is", "AVAILABLE" if hasMps else "NOT AVAILABLE") #MPS is AVAILABLE

print(f"Target device is {device}") #Target device is mps
if device == "cuda":
    print("GPU type is", torch.cuda.get_device_name(0))

# Seed the NN weight initialization and the batch shuffling
torch.manual_seed(randomSeed)




# ============================================================
# Helper functions
# ============================================================

def position_in_cell(theta):
    """
    Position of theta inside its cell, in units of cell width,
    in [-0.5, 0.5) with 0 at the cell centre.
    """
    return np.mod((theta - cellEdgeOffset)/cellWidth, 1.0) - 0.5

def position_in_layer_cell(theta, layer):
    """
    Position inside a cell of the given layer, in units of the width of
    that cell, in [-0.5, 0.5). The fine-cell and merged-cell edges both lie
    on cellEdgeOffset + k*(cellWidth/4).
    """
    width = layerMergedCells[layer]*cellWidth/4
    return np.mod((theta - cellEdgeOffset)/width, 1.0) - 0.5

def wrap_angle(dphi):
    """Angle difference wrapped to (-pi, pi]."""
    return np.angle(np.exp(1j*dphi))

def position_in_phi_cell(phi):
    """
    Position of phi inside its tower of the sliding-window clustering
    (towers start at phi = -pi), in units of the phi cell width, in
    [-0.5, 0.5). 2 pi is a whole number of cells, so it is continuous across
    phi = +-pi.
    """
    return np.mod((phi + np.pi)/phiCellWidth, 1.0) - 0.5

def layer_phi_offsets(layer_phi, layer_frac, phi_cl):
    """phi_L - phi_cl (wrapped) in units of the phi cell width, 0 for empty layers."""
    return np.where(layer_frac > 0, wrap_angle(layer_phi - phi_cl[:, None])/phiCellWidth, 0.)

def read_layer_columns(file, events, e_clusters):
    """
    Per-layer position in cell, energy fraction and phi of the most
    energetic cluster of each event, from the shape parameters. Returns
    three (nentries, nLayers) arrays, zero for events without clusters and
    for empty layers.
    """
    meta = file['metadata'].arrays(['GPStringKeys', 'GPStringValues'],
                                   library='np', entry_stop=1)
    keys = list(meta['GPStringKeys'][0])
    names = list(meta['GPStringValues'][0][keys.index(clusters + '__shapeParameterNames')])
    shape = events.arrays([f'_{clusters}_shapeParameters',
                           f'{clusters}/{clusters}.shapeParameters_begin'],
                          library='np')
    values = shape[f'_{clusters}_shapeParameters']
    begins = shape[f'{clusters}/{clusters}.shapeParameters_begin']
    i_theta = np.array([names.index(f'theta_EMB_layer_{i}') for i in range(nLayers)])
    i_frac = np.array([names.index(f'energy_fraction_EMB_layer_{i}') for i in range(nLayers)])
    i_phi = np.array([names.index(f'phi_EMB_layer_{i}') for i in range(nLayers)])
    nu = np.zeros((len(e_clusters), nLayers))
    frac = np.zeros((len(e_clusters), nLayers))
    phi = np.zeros((len(e_clusters), nLayers))
    for entry in range(len(e_clusters)):
        if len(e_clusters[entry]) == 0:
            continue
        b = begins[entry][e_clusters[entry].argmax()]
        frac[entry] = values[entry][b + i_frac]
        phi[entry] = values[entry][b + i_phi]
        theta = values[entry][b + i_theta]
        for layer in range(nLayers):
            if frac[entry, layer] > 0:
                nu[entry, layer] = position_in_layer_cell(theta[layer], layer)
    return nu, frac, phi

def check_geometry(geometry, filename):
    """
    Refuse corrections derived with a different cell geometry: they are
    functions of nu, which depends on the cell width and edge positions.
    """
    if geometry != cellGeometry:
        raise RuntimeError(
            'Cell geometry in %s (%r) does not match the one configured '
            'here (%r). The corrections are functions of the position in '
            'the cell and would be misapplied - retrain them '
            '(doTraining = True).' % (filename, geometry, cellGeometry)
        )

def make_interpolator(x, y, method='spline', smoothing=0.0001):

    if method == 'spline':
        return BSpline(*splrep(x, y, s=smoothing))
    elif method == 'pchip':
        return PchipInterpolator(x, y)
    elif method == 'periodicspline':
        return CubicSpline(x, y, bc_type="periodic")
    else:
        raise ValueError(
            f"Unknown interpolation method '{method}'. "
            "Use 'spline' or 'pchip'."
        )

def make_scurve(xvalues, yvalues, nbins=50, xmin=-0.5, xmax=0.5,
                min_entries=20, method='spline', smoothing=0.0001):

    """
    Build an S-curve from the mean y-value in bins of x.

    Parameters
    ----------
    xvalues : array-like -> X values, e.g. dtheta_cl.
    yvalues : array-like -> Y values, e.g. dtheta.
    nbins : int -> Number of bins in x.
    xmin, xmax : float -> Range of x.
    min_entries : int -> Minimum number of entries required in a bin.
    method : str -> Interpolation method:
        'spline' -> cubic smoothing spline
        'pchip'  -> PCHIP interpolator
    smoothing : float -> Smoothing parameter passed to splrep when
        method='spline'.

    Returns
    -------
    interpolator : BSpline or PchipInterpolator.
    binx : ndarray -> Centers of all x bins.
    binmean : ndarray -> Mean y-value in each x bin. NaN for bins with
        fewer than min_entries entries.
    binentries : ndarray -> Number of entries in each x bin.
    """

    # Bin x
    binedges = np.linspace(xmin, xmax, nbins + 1)
    binx = 0.5 * (binedges[:-1] + binedges[1:])

    # Calculate number of entries and sum of y
    binentries, _ = np.histogram(xvalues, bins=binedges)
    binsum, _ = np.histogram(xvalues, bins=binedges, weights=yvalues)

    # Calculate mean y in each bin
    binmean = np.full(nbins, np.nan)
    valid = binentries >= min_entries
    binmean[valid] = (binsum[valid] / binentries[valid])

    # Keep only populated bins
    valid = np.isfinite(binmean)
    x = binx[valid]
    y = binmean[valid]
    if len(x) < 4:
        raise RuntimeError('Not enough populated bins to build interpolator')

    # Build interpolator
    if method == 'periodicspline':
        # Add periodic endpoint. Does not work, needs fix so that y is the same at lower and upper edge
        x_periodic = np.concatenate(([xmin], x, [xmax]))
        y_periodic = np.concatenate(([y[-1]], y, [y[0]]))
        return make_interpolator(x_periodic, y_periodic, method, smoothing), binx, binmean, binentries
    elif method == 'spline':
        # add full set of points below -0.5/above 0.5 to help spline at edges
        x_ext = np.concatenate((x - 1.0, x, x + 1.0))
        y_ext = np.concatenate((y, y, y))
        #print(x_ext)
        #print(y_ext)
        return make_interpolator(x_ext, y_ext, method, smoothing), binx, binmean, binentries
    else:
        return make_interpolator(x, y, method, smoothing), binx, binmean, binentries

def evaluate_spline_safe(spline, x, xmin, xmax):
    """
    Evaluate a spline only inside the range used to construct it.
    Values outside the range are set to zero.
    """
    result = np.zeros_like(x, dtype=float)
    mask = ( (x >= xmin) & (x <= xmax))
    result[mask] = spline(x[mask])

    return result

def calculate_resolution(values):
    """
    Return mean and RMS.
    """
    mean = np.mean(values)
    rms = np.std(values)

    return mean, rms

def apply_energy_dependent_spline(
    dtheta_cl_values,
    p_values,
    energy_bins,
    splines
):
    correction = np.zeros_like(dtheta_cl_values)

    for j, spline in splines.items():

        mask = (
            (p_values >= energy_bins[j]) &
            (p_values < energy_bins[j + 1])
        )

        correction[mask] = spline(dtheta_cl_values[mask])

    return correction

def gaussian(x, mu, sigma, amplitude=1.0):
    """
    Gaussian with a free normalization.

    The amplitude has to be a fit parameter: fit_gaussian() normalizes
    the data over the fit window, while this expression integrates to
    one over the whole real line. For a narrow window the two disagree
    (a +-2 sigma window holds only 95.45% of a Gaussian) and with a
    fixed normalization that mismatch is absorbed into sigma, biasing
    it by an amount that depends on the window and on the size of the
    non-Gaussian tails.
    """
    return (amplitude / np.sqrt(2.0 * np.pi) / sigma
            * np.exp(-0.5 * ((x - mu) / sigma) ** 2))

def fit_gaussian(values, nbins=50, xmin=-0.2, xmax=0.2, sigma_initial=0.07):
    """
    Fill a histogram and fit its normalized distribution
    with a Gaussian using iminuit.

    Returns
    -------
    h : hist.Hist -> Histogram.
    minimizer : iminuit.Minuit -> Completed Gaussian fit.
    norm : float -> Histogram normalization.
    """

    lo, hi = xmin, xmax
    amplitude_initial = 1.0

    for _ in range(fitCoreIterations if fitCoreNsigma else 1):

        h = hist.Hist(hist.axis.Regular(nbins, lo, hi, name="$\\nu$"))
        h.fill(values)

        # Normalize histogram to unit integral.
        #
        # h.values() contains counts, so the factor below converts
        # counts into a density.
        norm = (len(h.axes[0].widths)/(h.axes[0].edges[-1] - h.axes[0].edges[0])/h.sum())


        loss = iminuit.cost.LeastSquares(
            h.axes[0].centers, h.values() * norm, np.sqrt(h.variances()) * norm, gaussian
        )

        # Ignore empty bins
        loss.mask = h.variances() > 0

        # perform minimization
        minimizer = iminuit.Minuit(
            loss, mu=0.0, sigma=sigma_initial, amplitude=amplitude_initial
        )
        minimizer.migrad()
        minimizer.hesse()

        if not fitCoreNsigma:
            break

        # Narrow the window onto the core for the next iteration, never
        # widening beyond the range originally requested.
        mu = minimizer.values['mu']
        sigma = minimizer.values['sigma']
        new_lo = max(xmin, mu - fitCoreNsigma * sigma)
        new_hi = min(xmax, mu + fitCoreNsigma * sigma)

        # Stop once the window stops moving
        if (abs(new_lo - lo) < 0.01 * (hi - lo) and
                abs(new_hi - hi) < 0.01 * (hi - lo)):
            break

        lo, hi = new_lo, new_hi
        sigma_initial = sigma
        amplitude_initial = minimizer.values['amplitude']

    return h, minimizer, loss, norm


def report_energy_response(e_cl, p_part, with_cluster):
    """
    Print the E_cl / E_true response.

    Worth looking at before enabling the energy-match cut: it only
    means what it is supposed to mean if the cluster energy is calibrated
    to the EM scale, i.e. if the median response is close to 1.
    """

    response = e_cl[with_cluster] / p_part[with_cluster]
    print(
        'E_cl / E_true: median = %.3f, 16-84%% = [%.3f, %.3f]'
        % (
            np.median(response),
            np.percentile(response, 16),
            np.percentile(response, 84),
        )
    )


def expected_energy_resolution(energy, stochastic, constant):
    """Relative energy resolution a/sqrt(E) (+) c, with E in GeV."""

    return np.sqrt(stochastic ** 2 / energy + constant ** 2)


def energy_match_mask(e_cl, p_part, nsigma, stochastic, constant):
    """
    Select clusters whose energy matches that of the primary particle,
    within nsigma of the expected energy resolution at the true energy.

    Scaling the window with the resolution keeps the efficiency of the
    cut roughly constant across the energy range.

    Uses MC truth, so it defines a cleaner sample for quoting the
    intrinsic resolution; it cannot be reproduced on data.
    """

    tolerance = nsigma * expected_energy_resolution(
        p_part, stochastic, constant
    )
    return np.abs(e_cl / p_part - 1.0) < tolerance


def quantile_half_width(values, nboot=100, seed=0):
    """
    Half of the range between the 16% and 84% quantiles, and its bootstrap
    uncertainty.
    """
    q16, q84 = np.percentile(values, [16, 84])
    rng = np.random.default_rng(seed)
    boot = np.empty(nboot)
    for i in range(nboot):
        sample = rng.choice(values, size=len(values), replace=True)
        b16, b84 = np.percentile(sample, [16, 84])
        boot[i] = 0.5*(b84 - b16)
    return 0.5*(q84 - q16), float(np.std(boot))

def median_with_error(values, nboot=100, seed=0):
    """Median and its bootstrap uncertainty."""
    rng = np.random.default_rng(seed)
    boot = np.array([np.median(rng.choice(values, size=len(values), replace=True))
                     for _ in range(nboot)])
    return float(np.median(values)), float(np.std(boot))

def plot_gaussian_fit_check(h, minimizer, norm, xlabel, title, filename,
                            quantiles=None):
    """
    Draw a fitted histogram together with its Gaussian and the per-bin
    pulls, to judge the quality of the fit by eye.

    Takes the histogram, minimizer and normalization returned by
    fit_gaussian(), so that what is drawn is exactly what was fitted
    rather than a re-filled copy of it.
    """

    centers = h.axes[0].centers
    counts = h.values()
    errors = np.sqrt(h.variances())

    mu = minimizer.values['mu']
    sigma = minimizer.values['sigma']

    # fit_gaussian() fits a density, so dividing by norm returns counts
    model = gaussian(centers, *minimizer.values) / norm

    fig, (ax, ax_pull) = plt.subplots(
        2, 1, sharex=True, figsize=(7, 7),
        gridspec_kw={'height_ratios': [3, 1]}
    )

    ax.errorbar(centers, counts, yerr=errors, fmt='o', ms=3, color='black',
                label='MC')
    xfine = np.linspace(h.axes[0].edges[0], h.axes[0].edges[-1], 500)
    ax.plot(xfine, gaussian(xfine, *minimizer.values) / norm,
            label='Gaussian fit')

    fit_info = [
        f"$\\chi^2$/$n_\\mathrm{{dof}}$ = {minimizer.fval:.1f} / "
        f"{minimizer.ndof:.0f} = {minimizer.fmin.reduced_chi2:.2f}",
    ]
    for p, v, e in zip(
        minimizer.parameters, minimizer.values, minimizer.errors
    ):
        fit_info.append(f"{p} = ${v:.4f} \\pm {e:.4f}$")

    if quantiles is not None:
        q16, q84 = quantiles
        for q in quantiles:
            ax.axvline(q, color='tab:red', linestyle='--', lw=1)
        ax.plot([], [], color='tab:red', linestyle='--', lw=1,
                label=f'16%-84% quantiles, half width {0.5*(q84 - q16):.4f}')

    ax.set_ylabel('Entries')
    ax.set_title(title)
    ax.legend(title="\n".join(fit_info), frameon=False)

    # Pulls, for the same bins that entered the fit (fit_gaussian masks
    # out the empty ones)
    used = errors > 0
    pull = (counts[used] - model[used]) / errors[used]

    ax_pull.axhline(0.0, color='grey', linestyle='--')
    for level in (-3.0, 3.0):
        ax_pull.axhline(level, color='grey', linestyle=':')
    ax_pull.plot(centers[used], pull, 'o', ms=3, color='black')

    # Show at least +-5 so that a good fit does not look noisy, but do
    # not clip a bad one: the size of the pulls is the whole point.
    limit = max(5.0, 1.1 * float(np.max(np.abs(pull))))
    ax_pull.set_ylim(-limit, limit)
    ax_pull.set_xlabel(xlabel)
    ax_pull.set_ylabel('pull')

    fig.tight_layout()
    fig.savefig(filename)
    if debug:
        plt.show()
    plt.close(fig)


def build_nn_features(x_raw, feature_names):
    """
    Build the NN input matrix from the raw X columns.

    The energy enters as log(E), matching the S(nu,E) = A(nu) +
    B(nu) log(E) parametrization used for the splines.

    Parameters
    ----------
    x_raw : ndarray -> Array with columns
        (nu, e_cl, r_cl, p_part, theta_part, theta_cl,
         nu of layers 0..nLayers-1, energy fraction of layers 0..nLayers-1,
         phi offset of layers 0..nLayers-1). nu is the position in the theta
         or phi cell, depending on correctionTarget.
    feature_names : list of str -> Features to build, see nn_features.

    Returns
    -------
    ndarray -> Feature matrix, one column per feature ('nu_sincos'
        contributes two).
    """

    nu = x_raw[:, 0]
    e_cl = x_raw[:, 1]
    r_cl = x_raw[:, 2]
    theta_cl = x_raw[:, 5]
    nu_layers = x_raw[:, 6:6 + nLayers]
    frac_layers = x_raw[:, 6 + nLayers:6 + 2*nLayers]
    dphi_layers = x_raw[:, 6 + 2*nLayers:6 + 3*nLayers]

    columns = []
    for name in feature_names:
        if name == 'nu_sincos':
            columns.append(np.sin(2.0 * np.pi * nu))
            columns.append(np.cos(2.0 * np.pi * nu))
        elif name == 'nu':
            columns.append(nu)
        elif name == 'logE':
            columns.append(np.log(e_cl))
        elif name == 'r_cl':
            columns.append(r_cl)
        elif name == 'theta_cl':
            columns.append(theta_cl)
        elif name.startswith('nu_sincos_L'):
            layer = int(name[len('nu_sincos_L'):])
            columns.append(np.sin(2.0 * np.pi * nu_layers[:, layer]))
            columns.append(np.cos(2.0 * np.pi * nu_layers[:, layer]))
        elif name.startswith('efrac_L'):
            columns.append(frac_layers[:, int(name[len('efrac_L'):])])
        elif name.startswith('dphi_L'):
            columns.append(dphi_layers[:, int(name[len('dphi_L'):])])
        else:
            raise ValueError(
                f"Unknown NN feature '{name}'. Use 'nu_sincos', 'nu', "
                "'logE', 'r_cl', 'theta_cl', 'nu_sincos_L<i>', 'efrac_L<i>' or 'dphi_L<i>'."
            )

    return np.stack(columns, axis=1)


# ============================================================
# Persistence of the corrections
#
# The splines are stored as plain JSON (knots/coefficients for the
# 1D spline, grid and values for the 2D interpolation) rather than
# pickled objects, so that the file stays readable, portable across
# scipy versions, and usable from other languages.
# ============================================================

def interpolator_to_dict(spline):
    """Serialize a 1D scipy interpolator to a JSON-friendly dict."""

    if isinstance(spline, BSpline):
        return {
            'type': 'bspline',
            't': np.asarray(spline.t).tolist(),
            'c': np.asarray(spline.c).tolist(),
            'k': int(spline.k),
        }

    # PchipInterpolator and CubicSpline are both PPoly subclasses
    if isinstance(spline, PPoly):
        return {
            'type': 'ppoly',
            'c': np.asarray(spline.c).tolist(),
            'x': np.asarray(spline.x).tolist(),
        }

    raise TypeError(
        f'Cannot serialize interpolator of type {type(spline).__name__}'
    )


def interpolator_from_dict(payload):
    """Rebuild a 1D interpolator written by interpolator_to_dict()."""

    if payload['type'] == 'bspline':
        return BSpline(
            np.asarray(payload['t']), np.asarray(payload['c']), payload['k']
        )
    if payload['type'] == 'ppoly':
        return PPoly(np.asarray(payload['c']), np.asarray(payload['x']))

    raise ValueError(f"Unknown interpolator type '{payload['type']}'")


def make_correction_no_energy(scurve, numin, numax):
    """Energy-independent correction S(nu), zero outside [numin, numax]."""

    def correction_no_energy(nu):
        return evaluate_spline_safe(scurve, nu, numin, numax)

    return correction_no_energy


def make_correction_2D(interpolator, nu_grid, log_energy_centers):
    """Correction S(nu, log E) from the 2D response surface."""

    def correction_2D(nu, energy):

        correction = np.zeros_like(nu, dtype=float)

        valid = (
            (energy > 0) &
            (nu >= nu_grid.min()) &
            (nu <= nu_grid.max())
        )

        if np.any(valid):
            # Keep evaluation inside the energy range of the response grid
            log_energy = np.clip(
                np.log(energy[valid]),
                log_energy_centers.min(),
                log_energy_centers.max()
            )
            points = np.column_stack((log_energy, nu[valid]))
            correction[valid] = interpolator(points)

        return correction

    return correction_2D


def save_corrections(filename, scurve_no_energy, nu_range,
                     log_energy_centers, nu_grid, response, geometry):
    """Write the spline corrections to a JSON file."""

    payload = {
        'format_version': 1,
        'geometry': geometry,
        'nu_range': [float(nu_range[0]), float(nu_range[1])],
        'scurve_no_energy': interpolator_to_dict(scurve_no_energy),
        'scurve_2D': {
            'log_energy_centers': np.asarray(log_energy_centers).tolist(),
            'nu_grid': np.asarray(nu_grid).tolist(),
            'response': np.asarray(response).tolist(),
        },
    }

    os.makedirs(os.path.dirname(filename) or '.', exist_ok=True)
    with open(filename, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f'Wrote spline corrections to {filename}')


def load_corrections(filename):
    """
    Read a JSON file written by save_corrections().

    Returns
    -------
    correction_no_energy : callable -> S(nu)
    correction_2D : callable -> S(nu, energy)
    payload : dict -> the raw file contents, including the geometry used.
    """

    with open(filename) as f:
        payload = json.load(f)

    numin, numax = payload['nu_range']
    scurve = interpolator_from_dict(payload['scurve_no_energy'])

    grid = payload['scurve_2D']
    log_energy_centers = np.asarray(grid['log_energy_centers'])
    nu_grid = np.asarray(grid['nu_grid'])
    response = np.asarray(grid['response'])

    interpolator = RegularGridInterpolator(
        (log_energy_centers, nu_grid),
        response,
        method='linear',
        bounds_error=False,
        fill_value=None
    )

    print(f'Loaded spline corrections from {filename}')

    return (
        make_correction_no_energy(scurve, numin, numax),
        make_correction_2D(interpolator, nu_grid, log_energy_centers),
        payload,
    )


# ============================================================
# Persistence of the neural network
# ============================================================

def log_energy_weights(e_train, e_other):
    """
    Event weights flattening (partially, see logEWeightPower) the log E
    distribution of the training events. Returns the weights of the
    training events and of the events e_other, with the same function.
    """
    edges = np.linspace(np.log(e_train.min()), np.log(e_train.max()), logEWeightBins + 1)
    counts, _ = np.histogram(np.log(e_train), bins=edges)
    density = np.where(counts > 0, counts/np.mean(counts[counts > 0]), np.inf)

    def weights(e):
        idx = np.clip(np.digitize(np.log(e), edges) - 1, 0, logEWeightBins - 1)
        return np.minimum((1.0/density[idx])**logEWeightPower, maxEventWeight)

    w_train, w_other = weights(e_train), weights(e_other)
    norm = np.mean(w_train)
    return w_train/norm, w_other/norm


def build_model(nfeatures, hidden=(64, 64), dropout=0.0):
    """
    The regression network.

    SiLU rather than ReLU because the target S-curve is smooth: a
    piecewise-linear ReLU net approximates it with kinks.
    """

    layers = []
    width = nfeatures
    for h in hidden:
        layers += [nn.Linear(width, h), nn.SiLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        width = h
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


class NormalizedRegressor(nn.Module):
    """
    The network together with its input normalization, so that the
    exported artifact consumes raw (unnormalized) features and callers
    do not have to carry the training-set mean and standard deviation
    around separately.
    """

    def __init__(self, model, input_mean, input_std):
        super().__init__()
        self.model = model
        self.register_buffer('input_mean', input_mean)
        self.register_buffer('input_std', input_std)

    def forward(self, x):
        return self.model((x - self.input_mean) / self.input_std)


def save_nn(wrapper, feature_names, checkpoint_file, onnx_file):
    """
    Write the trained network twice: a torch checkpoint used by this
    script's own load path, and an ONNX graph for use outside Python.

    The ONNX export is best-effort - it needs the optional `onnx`
    package, and a missing one must not discard a finished training.
    """

    # Export from a CPU copy: the caller may be holding this module on
    # the GPU, and both torch.save and the ONNX tracer are simpler to
    # reason about with everything on one device.
    wrapper = copy.deepcopy(wrapper).cpu().eval()
    nfeatures = int(wrapper.input_mean.numel())

    os.makedirs(os.path.dirname(checkpoint_file) or '.', exist_ok=True)
    torch.save(
        {
            'state_dict': wrapper.state_dict(),
            'features': list(feature_names),
            'nfeatures': nfeatures,
            'hidden': list(nn_hidden),
            'dropout': nn_dropout,
            'geometry': cellGeometry,
        },
        checkpoint_file
    )
    print(f'Wrote NN checkpoint to {checkpoint_file}')

    try:
        # dynamo=False pins the legacy exporter, which becomes non-default
        # in torch 2.9. The dynamo exporter additionally needs onnxscript.
        torch.onnx.export(
            wrapper,
            torch.zeros(1, nfeatures),
            onnx_file,
            input_names=['features'],
            output_names=['correction'],
            dynamic_axes={
                'features': {0: 'batch'},
                'correction': {0: 'batch'},
            },
            dynamo=False,
        )
        print(f'Wrote ONNX model to {onnx_file}')
    except Exception as exc:
        # A failed optional export must not discard a finished training,
        # but do not guess the cause - report what actually happened.
        print(f'WARNING: ONNX export failed ({type(exc).__name__}: {exc})')
        print(f'         The checkpoint {checkpoint_file} was still written.')
        return

    # Check the exported graph reproduces the torch model, so that a
    # silently wrong export is not published downstream.
    try:
        import onnxruntime
    except ImportError:
        print('         (install onnxruntime to verify the ONNX export)')
        return

    probe = torch.randn(64, nfeatures)
    with torch.no_grad():
        expected = wrapper(probe).reshape(-1).numpy()
    session = onnxruntime.InferenceSession(
        onnx_file, providers=['CPUExecutionProvider']
    )
    got = session.run(
        None, {'features': probe.numpy().astype(np.float32)}
    )[0].reshape(-1)
    print(
        f'ONNX vs torch max abs difference: {np.max(np.abs(expected - got)):.3e}'
    )


def load_nn(checkpoint_file):
    """Rebuild the network written by save_nn()."""

    checkpoint = torch.load(checkpoint_file, map_location='cpu')
    nfeatures = checkpoint['nfeatures']

    wrapper = NormalizedRegressor(
        build_model(nfeatures, checkpoint.get('hidden', (64, 64)), checkpoint.get('dropout', 0.0)),
        torch.zeros(nfeatures), torch.ones(nfeatures)
    )
    wrapper.load_state_dict(checkpoint['state_dict'])
    wrapper.eval()

    print(
        f'Loaded NN from {checkpoint_file} '
        f'(features: {checkpoint["features"]})'
    )

    # checkpoints written before the geometry was stored have none
    return wrapper, checkpoint['features'], checkpoint.get('geometry')


def save_resolution_fit(filename, label, energies, methods, metadata, uncorrected=None):
    """
    Write the angular resolution points and their a/sqrt(E) (+) c fit.

    The file is self-describing (it carries its own units and fit model)
    so that plot_paper.py can tell it apart from the energy-resolution
    files, which quote a resolution in percent.

    Parameters
    ----------
    filename : str -> Output path.
    label : str -> Detector label used in comparison plots.
    energies : array-like -> Particle energies, in GeV.
    methods : dict -> Per correction method, the resolutions (mrad),
        their uncertainties, and the fitted (a, c) with uncertainties.
    metadata : dict -> Provenance (cell geometry, NN configuration, ...).
    uncorrected : dict -> Optional statistics of the uncorrected residual.
    """

    payload = {
        'format_version': 1,
        'quantity': 'angular_resolution',
        'angle': correctionTarget,
        'label': label,
        'energy_unit': 'GeV',
        'resolution_unit': 'mrad',
        'fit_model': 'sqrt(a**2/E + c**2)',
        'energies': np.asarray(energies).tolist(),
        'methods': methods,
        'metadata': metadata,
    }
    if uncorrected is not None:
        payload['uncorrected'] = uncorrected

    os.makedirs(os.path.dirname(filename) or '.', exist_ok=True)
    with open(filename, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f'Wrote angular resolution fit results to {filename}')


def make_nn_predictor(wrapper, feature_names, device):
    """Return predict(X_raw) -> correction, for the raw X column layout."""

    # Work on a copy: Module.to() moves in place, so moving the caller's
    # module to the GPU here would break a later CPU-side export.
    wrapper = copy.deepcopy(wrapper).to(device).eval()

    def predict_nn(x_raw):
        features = torch.tensor(
            build_nn_features(x_raw, feature_names), dtype=torch.float32
        )
        with torch.no_grad():
            return wrapper(features.to(device)).reshape(-1).cpu().numpy()

    return predict_nn


#======================================================
# Training
#======================================================

# Set by the training block, or by the loading block below
predict_nn = None

if doTraining:

    #------------------------------
    # read continuous energy sample
    #------------------------------

    filename = os.path.join(samplesDir, trainingDir + trainingFile)
    print('Reading file %s' % filename)
    with uproot.open(filename) as file:
        if debug:
            print('File contains the following keys:')
            print(file.keys())

        print('Reading tree %s' % treeName)

        events = file[treeName]
        if debug:
            print('Branches of tree %s:' % treeName)
            events.show()

        arr = events.arrays(
            [
                'MCParticles/MCParticles.momentum.x',
                'MCParticles/MCParticles.momentum.y',
                'MCParticles/MCParticles.momentum.z',
                f'{clusters}/{clusters}.energy',
                f'{clusters}/{clusters}.position.x',
                f'{clusters}/{clusters}.position.y',
                f'{clusters}/{clusters}.position.z',
            ],
            library='np')

        px_part = arr['MCParticles/MCParticles.momentum.x']
        py_part = arr['MCParticles/MCParticles.momentum.y']
        pz_part = arr['MCParticles/MCParticles.momentum.z']
        e_clusters = arr[f'{clusters}/{clusters}.energy']
        x_clusters = arr[f'{clusters}/{clusters}.position.x']
        y_clusters = arr[f'{clusters}/{clusters}.position.y']
        z_clusters = arr[f'{clusters}/{clusters}.position.z']

        # per-layer position in cell and energy fraction
        layer_nu, layer_frac, layer_phi = read_layer_columns(file, events, e_clusters)

        nentries = len(px_part)
        print('Number of entries: %d' % nentries)

        p_part = np.zeros(nentries)
        theta_part = np.zeros(nentries)
        phi_part = np.zeros(nentries)

        e_cl = np.zeros(nentries)
        theta_cl = np.zeros(nentries)
        phi_cl = np.zeros(nentries)
        r_cl = np.zeros(nentries)

        dtheta_cl = np.zeros(nentries)

        for entry in range(nentries):
            #print(entry)

            # p, theta, phi of generated particle (1/event)
            p_part[entry] = sqrt(
                px_part[entry][0]**2 +
                py_part[entry][0]**2 +
                pz_part[entry][0]**2
            )

            phi_part[entry] = atan2(
                py_part[entry][0],
                px_part[entry][0]
            )

            theta_part[entry] = acos(pz_part[entry][0]/p_part[entry])
            # print(p_part[entry], theta_part[entry], phi_part[entry])

            if len(e_clusters[entry]) == 0:
                print(f"Warning: No clusters found for entry {entry}, momentum: {p_part[entry]:.2f} GeV. Skipping this entry.")
                e_cl[entry] = 0
                continue

            # find most energetic cluster
            emax = np.max(e_clusters[entry])
            imax = e_clusters[entry].argmax()
            # print(imax, emax)

            # e, theta, phi, r of cluster
            e_cl[entry] = e_clusters[entry][imax]
            r_cl[entry] = sqrt(x_clusters[entry][imax]**2 + y_clusters[entry][imax]**2)
            phi_cl[entry] = atan2(y_clusters[entry][imax],x_clusters[entry][imax])
            theta_cl[entry] = atan2(r_cl[entry], z_clusters[entry][imax])
            # print(e_cl[entry], theta_cl[entry], phi_cl[entry])

            # position inside the cell
            dtheta_cl[entry] = position_in_cell(theta_cl[entry])

    #------------------------------------------------------------
    # calculate the residuals (for theta: normalised to cell width)
    #------------------------------------------------------------

    dtheta = (theta_cl - theta_part)/cellWidth
    dphi = phi_cl - phi_part
    de = e_cl - p_part
    layer_dphi = layer_phi_offsets(layer_phi, layer_frac, phi_cl)
    if correctionTarget == 'phi':
        # from here on dtheta_cl and dtheta are the position in the phi cell
        # and the wrapped phi residual, in units of the phi cell width
        dtheta_cl = position_in_phi_cell(phi_cl)
        dtheta = wrap_angle(phi_cl - phi_part)/phiCellWidth

    #------------------------------------------------------------
    # keep only entries with clusters
    #------------------------------------------------------------

    valid_entries = e_cl > 0
    report_energy_response(e_cl, p_part, valid_entries)

    if applyEnergyMatchCut:
        matched = energy_match_mask(
            e_cl, p_part, energyMatchNsigma,
            energyResolutionStochastic, energyResolutionConstant
        )
        print(
            f'Energy-match cut at {energyMatchNsigma:g} x '
            f'[{energyResolutionStochastic:g}/sqrt(E) (+) '
            f'{energyResolutionConstant:g}]: '
            f'keeps {np.sum(valid_entries & matched)} of '
            f'{np.sum(valid_entries)} clusters'
        )
        valid_entries = valid_entries & matched

    p_part = p_part[valid_entries]
    theta_part = theta_part[valid_entries]
    phi_part = phi_part[valid_entries]
    e_cl = e_cl[valid_entries]
    theta_cl = theta_cl[valid_entries]
    phi_cl = phi_cl[valid_entries]
    r_cl = r_cl[valid_entries]
    dtheta_cl = dtheta_cl[valid_entries]
    dtheta = dtheta[valid_entries]
    dphi = dphi[valid_entries]
    de = de[valid_entries]
    layer_nu = layer_nu[valid_entries]
    layer_frac = layer_frac[valid_entries]
    layer_dphi = layer_dphi[valid_entries]

    print('Number of valid entries with clusters: %d' % len(p_part))

    #------------------------------------------------------------
    # make some initial plots
    #------------------------------------------------------------

    # plot the generated particle spectra - energy
    plt.hist(p_part, 100, (0, 110))
    plt.xlabel('$E_{true}$ [GeV]')
    plt.tight_layout()
    plt.savefig(f'{plotDir}/training_part_p.pdf')
    if debug:
        plt.show()
    plt.close()

    # plot the reconstructed cluster energies
    plt.hist(e_cl, 50, (0, 110))
    # plt.legend()
    plt.xlabel('$E_{cl}$ [GeV]')
    plt.tight_layout()
    plt.savefig(f'{plotDir}/training_cl_e.pdf')
    if debug:
        plt.show()
    plt.close()

    # plot the generated particle spectra - theta
    plt.hist(theta_part*180/np.pi,50)
    # plt.legend()
    plt.xlabel('$\\theta_{true}$')
    plt.tight_layout()
    plt.savefig(f'{plotDir}/training_part_theta.pdf')
    if debug:
        plt.show()
    plt.close()

    # plot the generated particle spectra - phi
    plt.hist(phi_part*180/np.pi,50)
    # plt.legend()
    plt.xlabel('$\\phi_{true}$')
    plt.tight_layout()
    plt.savefig(f'{plotDir}/training_part_phi.pdf')
    if debug:
        plt.show()
    plt.close()

    # plot the reconstructed cluster theta
    plt.hist(theta_cl*180/np.pi,50)
    # plt.legend()
    plt.xlabel('$\\theta_{cl}$')
    plt.tight_layout()
    plt.savefig(f'{plotDir}/training_cl_theta.pdf')
    if debug:
        plt.show()
    plt.close()

    # plot the radial depth of the clusters
    plt.hist(r_cl, 50)
    plt.xlabel('$r_{cl}$ [mm]')
    # plt.legend()
    plt.tight_layout()
    plt.savefig(f'{plotDir}/training_cl_r.pdf')
    if debug:
        plt.show()
    plt.close()

    #------------------------------------------------------------
    # prepare inputs for the training
    #------------------------------------------------------------

    # pack Ninput arrays of length nentries into a 2D array N*nentries
    # I add to X also some spectator variables, such as theta_part, but
    # will not pass them to NN as input later
    # for this, I set the variable ninputs
    # Input matrix
    #
    # X[:,0] = dtheta_cl
    # X[:,1] = e_cl
    # X[:,2] = r_cl
    # X[:,3] = p_part       <-- MC only
    # X[:,4] = theta_part   <-- MC only
    # X[:,5] = theta_cl
    # X[:,6:6+nLayers] = position in cell of each layer barycentre
    # X[:,6+nLayers:6+2*nLayers] = energy fraction of each layer
    # X[:,6+2*nLayers:6+3*nLayers] = phi offset of each layer barycentre
    #
    # build_nn_features() selects which of these columns the NN sees,
    # according to the nn_features list.
    X = np.column_stack((dtheta_cl, e_cl, r_cl, p_part, theta_part, theta_cl,
                         layer_nu, layer_frac, layer_dphi))

    # define the target
    y = dtheta

    # train-test split for model evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=0.7, shuffle=True, random_state=randomSeed
    )

    #------------------------------------------------------------
    # make some plots in energy bins to check the S-shape effect and the residuals
    #------------------------------------------------------------

    # energy_min = max(0.5, np.min(p_part))
    # energy_max = np.max(p_part)
    energy_min = 0.0
    # 0to200: the last bin must not extend beyond 200 GeV, the few events with
    # E_cl > 200 GeV cannot fill the phi spline of a 198-220 GeV bin
    energy_max = 200. if highEnergy else 110.
    n_energy_bins = 10
    # bins linear in E
    energy_bins = np.linspace(energy_min, energy_max, n_energy_bins+1)
    energy_bin_centers = 0.5 * (energy_bins[:-1] + energy_bins[1:])
    # for log(E) bins
    # energy_bins = np.linspace( energy_min, energy_max, n_energy_bins)
    # energy_bin_centers = np.sqrt( energy_bins[:-1] * energy_bins[1:])

    print("Energy bins:")
    print(energy_bins)

    splines = {}

    # configuration for S-curve plors
    nbins_nu = 50
    dnu = 1.0/nbins_nu
    numin = -0.5
    numax = 0.5
    min_entries_nu = 20

    binedges_nu = np.linspace(numin, numax, nbins_nu + 1)
    binx_nu = 0.5 * (binedges_nu[:-1] + binedges_nu[1:])

    for j in range(len(energy_bins) - 1):

        emin = energy_bins[j]
        emax = energy_bins[j + 1]

        mask = (
            (p_part >= emin) &
            (p_part < emax)
        )

        # plot the theta residuals (cluster-particle)
        dtheta_bin = dtheta[mask]
        mean = np.mean(dtheta_bin)
        std = np.std(dtheta_bin)
        #print(mean, std)
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.text(0.75, 0.80, f'E = {emin:.1f}-{emax:.1f} GeV', transform=ax.transAxes)
        ax.text(0.75, 0.75, 'avg = %f' % mean, transform=ax.transAxes)
        ax.text(0.75, 0.70, 'std = %f' % std, transform=ax.transAxes)
        ax.hist(dtheta_bin,50,(-2.5/sqrt(50),2.5/sqrt(50)))
        ax.set_xlabel('$(\\theta_{cl}^{raw} - \\theta_{true})/\Delta\\theta$')
        plt.tight_layout()
        plt.savefig(f'{plotDir}/training_residuals_theta_E_{emin:.1f}-{emax:.1f}.pdf')
        if debug:
            plt.show()
        plt.close()

        # plot the theta residual vs cluster relative offset wrt cell center
        plt.scatter(dtheta_cl[mask], dtheta[mask], c ="blue")
        plt.xlabel('$\\nu$')
        plt.ylabel('$(\\theta_{cl}^{raw}-\\theta_{true})/\Delta\\theta$')
        plt.tight_layout()
        plt.savefig(f'{plotDir}/training_residuals_theta_vs_nu_E_{emin:.1f}-{emax:.1f}.pdf')
        if debug:
            plt.show()
        plt.close()

        #---------------------------------------------------------------------------------------
        # plot the theta residual vs cluster relative offset wrt cell center for training sample
        # determine the splines from the training sample
        # plot the residual for the test sample
        #---------------------------------------------------------------------------------------

        binedges = np.linspace(numin, numax, nbins_nu + 1)
        binx = 0.5 * (binedges[:-1] + binedges[1:])
        binmean = np.zeros_like(binx)

        # use 3 to apply cut on particle momentum, use 1 to apply cut on cluster energy
        mask_train = (
            (X_train[:, 1] >= emin) &
            (X_train[:, 1] < emax)
        )
        mask_test = (
            (X_test[:, 1] >= emin) &
            (X_test[:, 1] < emax)
        )

        # calculate residuals for training sample
        x_train = X_train[mask_train, 0]
        y_train_bin = y_train[mask_train]
        ntrain = np.sum(mask_train)

        binentries, _ = np.histogram(x_train, bins=binedges)
        binsum, _ = np.histogram(x_train, bins=binedges, weights=y_train_bin)

        # keep only bins with > 0 entries and calculate their average
        valid = binentries > 0
        binmean[valid] = binsum[valid] / binentries[valid]
        x = binx[valid]
        y = binmean[valid]

        # find the spline - need at least a few points for a cubic spline
        if len(x) < 4:
            print(f"WARNING: not enough points for spline ")
            continue
        # spline = BSpline(*splrep(x, y, s=spline_smoothing))
        # spline = make_interpolator(x, y, interpolation_method, spline_smoothing)
        spline, _, _, _ = make_scurve(x_train, y_train_bin, nbins_nu, -0.5, 0.5, 20, method=interpolation_method, smoothing=spline_smoothing)
        splines[j] = spline

        # print some info about the bins (range, number of events, number of non-empty nu bins)
        print(
            f"{emin:.3f} - {emax:.3f} GeV: "
            f"{np.sum(mask_train)} events, "
            f"{len(x)} non-empty bins"

        )

        #---------------------------------------------------------------------------------------
        # draw average residuals and spline for training sample
        #---------------------------------------------------------------------------------------
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.scatter(binx, binmean, c ="blue", label='MC (train sample)')
        ax.plot(binx, splines[j](binx), '-', label=f's={spline_smoothing}')
        ax.text(0.75,0.70,'E = [%.1f-%.1f] GeV' % (emin, emax), transform=ax.transAxes)
        ax.text(0.75,0.65,'N(train) = %d' % ntrain, transform=ax.transAxes)

        # overlay distribution for test sample
        x_test = X_test[mask_test, 0]
        y_test_bin = y_test[mask_test]
        ntest = np.sum(mask_test)

        binentries, _ = np.histogram(x_test, bins=binedges)
        binsum, _ = np.histogram(x_test, bins=binedges, weights=y_test_bin)
        valid = binentries > 0
        binmean[valid] = binsum[valid] / binentries[valid]

        ax.scatter(binx, binmean, facecolors="none", edgecolors ="red", label='MC (test sample)')
        ax.text(0.75,0.60,'N(test) = %d' % ntest, transform=ax.transAxes)

        # plot cosmetics
        ax.set_xlabel('$\\nu$')
        ax.set_ylabel('$(<\\theta_{cl}^{raw}>-\\theta_{true})/\Delta\\theta$')
        ax.legend()
        plt.tight_layout()
        plt.savefig(f'{plotDir}/training_residuals_theta_vs_nu_E_{emin:.1f}-{emax:.1f}.pdf')
        if debug:
            plt.show()
        plt.close()

    # plot the normalised theta residuals vs true theta
    # for j in range(len(energy_bins) - 1):
    #     mask = (
    #         (p_part >= energy_bins[j]) &
    #         (p_part < energy_bins[j + 1])
    #     )
    #     plt.scatter(theta_part[mask], dtheta_cl[mask], c ="blue")
    #     plt.xlabel('$\\theta_{true}$')
    #     plt.ylabel('$\\nu$')
    #     # overlay cell granularity
    #     thetamin = plt.xlim()[0]
    #     thetamax = plt.xlim()[1]
    #     imin = 1+int((thetamin-cellEdgeOffset)/cellWidth)
    #     imax = 1+int((thetamax-cellEdgeOffset)/cellWidth)
    #     for i in range(imin,imax):
    #         _theta = cellEdgeOffset + cellWidth*(i)
    #         plt.axvline(x = _theta, color = 'black')
    #     plt.tight_layout()
    #     plt.savefig(f'{plotDir}/training_nu_vs_part_theta_E_{energy_bins[j]:.1f}-{energy_bins[j+1]:.1f}.pdf')
    #     if debug:
    #         plt.show()
    #     plt.close()

    #---------------------------------------------------------------------------------------
    # plot the theta residuals (cluster-particle) of test sample after S-curve
    # correction using the B-spline fit to the training sample
    # overlay mean and std of corrected residuals
    #---------------------------------------------------------------------------------------
    dtheta_test = np.array(y_test)
    spline_correction = apply_energy_dependent_spline(
        X_test[:, 0],
        X_test[:, 1],
        energy_bins,
        splines
    )

    dtheta_corr = dtheta_test - spline_correction
    mean = np.mean(dtheta_corr)
    std = np.std(dtheta_corr)
    print(mean, std)
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.text(0.7, 0.75, 'avg = %f' % mean, transform=ax.transAxes)
    ax.text(0.7, 0.7, 'std = %f' % std, transform=ax.transAxes)
    ax.hist(dtheta_test, 50, (-0.3, 0.3), label='raw', alpha=0.5)
    ax.hist(dtheta_corr, 50, (-0.3, 0.3), label='corrected', alpha=0.5)
    ax.set_xlabel('$(\\theta_{cl}^{calib} - \\theta_{true})/\Delta\\theta$')
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{plotDir}/training_residuals_theta_after_S-curve_test_sample.pdf')
    if debug:
        plt.show()
    plt.close()

    h, m, loss, norm = fit_gaussian(dtheta_corr, 50, -0.2*fitRangeScale, 0.2*fitRangeScale)
    # print(norm)

    fig = plt.figure()
    ax = fig.add_subplot(111)
    (h * norm).plot(label='MC test sample')
    ax.plot(loss.x, gaussian(loss.x, *m.values), label='fit')
    # display legend with some fit info
    fit_info = [
        f"$\\chi^2$/$n_\\mathrm{{dof}}$ = {m.fval:.1f} / {m.ndof:.0f} = {m.fmin.reduced_chi2:.1f}",
    ]
    for p, v, e in zip(m.parameters, m.values, m.errors):
        fit_info.append(f"{p} = ${v:.3f} \\pm {e:.3f}$")
    plt.legend(title="\n".join(fit_info), frameon=False)
    #mu=0
    #sigma=0
    #ax.text(0.7, 0.75, 'avg = %f' % mu, transform=ax.transAxes)
    #ax.text(0.7, 0.7, 'std = %f' % sigma, transform=ax.transAxes)
    plt.tight_layout()
    plt.savefig(f'{plotDir}/training_residuals_theta_after_S-curve_test_sample_fit.pdf')
    if debug:
        plt.show()
    plt.close()

    #---------------------------------------------------------------------------------------
    # plot the theta residual vs cluster relative offset wrt cell center
    #---------------------------------------------------------------------------------------
    binsumcorr = np.zeros(nbins_nu)
    #for i in range(nentries):
    #    bin = int((dtheta_cl[i]-numin)/dnu)
    #    binsumcorr[bin] += dtheta_corr[i]

    for i in range(len(y_test)):
        bin = int((X_test[i][0]-numin)/dnu)
        binsumcorr[bin] += dtheta_corr[i]
    for bin in range(nbins_nu):
        if binentries[bin]>0:
            binsumcorr[bin] /= binentries[bin]

    plt.scatter(binx, binsumcorr, c ="blue", label='MC test sample')

    plt.xlabel('$\\nu$')
    plt.ylabel('$(<\\theta_{cl}^{calib}>-\\theta_{true})/\Delta\\theta$')

    plt.legend()
    plt.tight_layout()
    plt.savefig(f'{plotDir}/training_residuals_theta_vs_nu_after_S-curve_test_sample.pdf')
    if debug:
        plt.show()
    plt.close()

    #---------------------------------------------------------------------------------------
    # compare the B-splines
    #---------------------------------------------------------------------------------------
    fig, ax = plt.subplots()

    xplot = np.linspace(numin, numax, 500)

    for j, spline in splines.items():
        emin = energy_bins[j]
        emax = energy_bins[j + 1]

        ax.plot(
            xplot,
            spline(xplot),
            label=f'{emin:.1f}-{emax:.1f} GeV'
        )
        ax.set_ylim(-0.5, 0.5)

    ax.axhline(0, linestyle='--')
    ax.axvline(0, linestyle='--')

    ax.set_xlabel(r'$\nu$')
    ax.set_ylabel(r'$\langle(\theta_{cl}^{raw}-\theta_{true})/\Delta\theta\rangle$')

    ax.legend()

    fig.tight_layout()
    fig.savefig(f'{plotDir}/training_scurves_all_energy_bins.pdf')
    if debug:
        plt.show()
    plt.close(fig)

    #---------------------------------------------------------------------------------------
    # plot the difference between the B-splines
    #---------------------------------------------------------------------------------------
    reference_spline = splines[max(splines.keys())]
    fig, ax = plt.subplots()

    xplot = np.linspace(numin, numax, 500)

    for j, spline in splines.items():

        if j == max(splines.keys()):
            continue

        emin = energy_bins[j]
        emax = energy_bins[j + 1]

        difference = spline(xplot) - reference_spline(xplot)

        ax.plot(xplot, difference, label=f'{emin:.1f}-{emax:.1f} GeV')
    ax.axhline(0, linestyle='--')
    ax.set_xlabel(r'$\nu$')
    ax.set_ylabel(r'$S_E(\nu)-S_{ref}(\nu)$')
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        f'{plotDir}/training_scurves_energy_differences.pdf'
    )
    if debug:
        plt.show()
    plt.close(fig)



    # ============================================================
    # try to parametrise splines vs E
    # ============================================================

    # ============================================================
    # 1. NO ENERGY DEPENDENCE
    #
    # S(nu)
    #
    # Use the complete continuous-energy training sample.
    # ============================================================

    scurve_no_energy, \
    binx_no_energy, \
    binmean_no_energy, \
    binentries_no_energy = make_scurve(
        X_train[:, 0],
        y_train,
        nbins=nbins_nu,
        xmin=numin,
        xmax=numax,
        min_entries=min_entries_nu,
        method = interpolation_method
    )

    correction_no_energy = make_correction_no_energy(
        scurve_no_energy, numin, numax
    )


    # ============================================================
    # 2. LINEAR DEPENDENCE ON log(E)
    #
    # S(nu,E) = A(nu) + B(nu) log(E)
    #
    # IMPORTANT:
    #   the fit uses e_cl, consistently with what we do
    #   when applying the correction
    # ============================================================

    A = np.full(nbins_nu, np.nan)
    B = np.full(nbins_nu, np.nan)
    entries_logE = np.zeros(nbins_nu, dtype=int)
    logE_train = np.log(X_train[:, 1])

    for i in range(nbins_nu):

        mask = (
            (X_train[:, 0] >= binedges_nu[i]) &
            (X_train[:, 0] < binedges_nu[i + 1])
        )

        nentries = np.sum(mask)

        entries_logE[i] = nentries

        if nentries < min_entries_nu:
            continue

        x = logE_train[mask]
        ybin = y_train[mask]

        # y = B * log(E) + A
        B[i], A[i] = np.polyfit(x, ybin, 1)

    valid_logE = (np.isfinite(A) & np.isfinite(B) & (entries_logE >= min_entries_nu))

    if np.sum(valid_logE) < 4:
        raise RuntimeError('Not enough populated nu bins for log(E) parametrization')

    scurve_A = make_interpolator(binx_nu[valid_logE], A[valid_logE], method=interpolation_method, smoothing=0.0001)
    scurve_B = make_interpolator(binx_nu[valid_logE], B[valid_logE], method=interpolation_method, smoothing=0.0001)

    def correction_logE(nu, energy):

        correction = np.zeros_like(nu, dtype=float)
        valid = ((nu >= numin) & (nu <= numax) & (energy > 0))
        correction[valid] = (scurve_A(nu[valid]) + scurve_B(nu[valid]) * np.log(energy[valid]))

        return correction


    # ============================================================
    # 3. FULL 2D INTERPOLATION
    #
    # Build a continuous-energy response surface:
    #
    #       S(nu, log(E))
    #
    # directly from the continuous training sample.
    #
    # We first bin the training sample in (nu, log(E)),
    # calculate the mean response in each 2D bin, then interpolate
    # the populated grid.
    # ============================================================

    n_energy_bins = 10

    # Use quantile bins in cluster energy so that the bins have
    # approximately comparable statistics.

    energy_edges = np.quantile( X_train[:, 1], np.linspace(0, 1, n_energy_bins + 1 ))
    energy_edges = np.unique(energy_edges)
    if len(energy_edges) < 4:
        raise RuntimeError('Not enough distinct energy bins for 2D interpolation')

    n_energy_bins = len(energy_edges) - 1

    log_energy_edges = np.log(energy_edges)
    log_energy_centers = (0.5 *(log_energy_edges[:-1] + log_energy_edges[1:]))


    # ------------------------------------------------------------
    # 2D response grid
    # ------------------------------------------------------------

    response_2D = np.full((n_energy_bins, nbins_nu), np.nan)
    entries_2D = np.zeros((n_energy_bins, nbins_nu), dtype=int)
    logE_train = np.log(X_train[:, 1])

    for j in range(n_energy_bins):

        energy_mask = (
            (X_train[:, 1] >= energy_edges[j]) &
            (X_train[:, 1] < energy_edges[j + 1])
        )

        for i in range(nbins_nu):
            nu_mask = (
                (X_train[:, 0] >= binedges_nu[i]) &
                (X_train[:, 0] < binedges_nu[i + 1])
            )

            mask = (energy_mask & nu_mask)

            nentries = np.sum(mask)
            entries_2D[j, i] = nentries
            if nentries < min_entries_nu:
                continue

            response_2D[j, i] = np.mean(
                y_train[mask]
            )


    # ------------------------------------------------------------
    # Interpolation requires a complete rectangular grid.
    #
    # Fill missing points along nu using interpolation from the
    # populated bins. This is only used for isolated low-statistics
    # cells.
    # ------------------------------------------------------------

    for j in range(n_energy_bins):

        valid = np.isfinite(
            response_2D[j, :]
        )

        if np.sum(valid) < 4:
            continue

        response_2D[j, :] = np.interp(
            binx_nu,
            binx_nu[valid],
            response_2D[j, valid]
        )


    # ------------------------------------------------------------
    # If an entire energy slice is missing, interpolate that slice
    # from neighbouring energy slices.
    # ------------------------------------------------------------

    for i in range(nbins_nu):

        valid = np.isfinite(
            response_2D[:, i]
        )

        if np.sum(valid) < 2:
            continue

        response_2D[:, i] = np.interp(
            log_energy_centers,
            log_energy_centers[valid],
            response_2D[valid, i]
        )


    # Keep only nu columns where all energy slices are defined.
    valid_nu_2D = np.all(np.isfinite(response_2D), axis=0)

    if np.sum(valid_nu_2D) < 4:
        raise RuntimeError('Not enough complete nu bins for 2D interpolation')

    nu_grid_2D = binx_nu[valid_nu_2D]
    response_2D = response_2D[:, valid_nu_2D]


    interpolator_2D = RegularGridInterpolator(
        (log_energy_centers, nu_grid_2D),
        response_2D,
        method='linear',
        bounds_error=False,
        fill_value=None
    )

    correction_2D = make_correction_2D(
        interpolator_2D, nu_grid_2D, log_energy_centers
    )

    if exportModels:
        save_corrections(
            splineFile,
            scurve_no_energy,
            (numin, numax),
            log_energy_centers,
            nu_grid_2D,
            response_2D,
            cellGeometry,
        )


    # ============================================================
    # Plot the three response models
    # ============================================================

    xplot = np.linspace(numin, numax, 500)

    # ------------------------------------------------------------
    # No energy dependence
    # ------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(xplot, correction_no_energy(xplot), label='No energy dependence')
    ax.set_xlabel(
        r'$\nu = (\theta_{\mathrm{cl}}-\theta_{\mathrm{cell}})'
        r'/\Delta\theta_{\mathrm{cell}}$'
    )
    ax.set_ylabel(
        r'$\langle\Delta\theta\rangle/\Delta\theta_{\mathrm{cell}}$'
    )
    ax.set_ylim(-0.5, 0.5)
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{plotDir}/scurve_no_energy.pdf')
    plt.close(fig)


    # ------------------------------------------------------------
    # log(E) dependence
    # ------------------------------------------------------------

    energies_plot = np.array([0.5, 1.0, 10.0, 20.0, 50.0, 100.0])

    fig, ax = plt.subplots(figsize=(8, 6))

    for energy in energies_plot:

        correction = correction_logE(xplot, np.full_like(xplot, energy))
        ax.plot(xplot, correction, label=f'{energy:g} GeV')

    ax.set_xlabel(r'$\nu$')
    ax.set_ylabel(r'$S(\nu,E)$')
    ax.set_ylim(-0.5, 0.5)
    # ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{plotDir}/scurve_logE.pdf')
    plt.close(fig)


    # ------------------------------------------------------------
    # 2D interpolation
    # ------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 6))

    for energy in energies_plot:

        correction = correction_2D(xplot, np.full_like(xplot, energy))
        ax.plot(xplot, correction, label=f'{energy:g} GeV')

    ax.set_xlabel(r'$\nu$')
    ax.set_ylabel(r'$S(\nu,E)$')
    ax.set_ylim(-0.5, 0.5)
    # ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{plotDir}/scurve_2D.pdf')
    plt.close(fig)


    # ============================================================
    # Compare the three corrections on the TEST part of the
    # continuous training sample
    #
    # IMPORTANT:
    #
    #   correction is trained using p_part
    #   correction is applied using e_cl
    #
    # This tests the actual data-like use case.
    # ============================================================

    nu_test = X_test[:, 0]
    e_test = X_test[:, 1]

    corr_no_energy = correction_no_energy(nu_test)
    corr_logE = correction_logE(nu_test, e_test)
    corr_2D = correction_2D(nu_test, e_test)
    dtheta_corrected_no_energy = (y_test - corr_no_energy)
    dtheta_corrected_logE = (y_test - corr_logE)
    dtheta_corrected_2D = (y_test - corr_2D)


    # ============================================================
    # Print performance on the continuous test sample
    # ============================================================

    print()
    print('======================================================')
    print('Performance on continuous test sample')
    print('======================================================')

    h_no_energy, min_no_energy, loss_no_energy, norm_no_energy = fit_gaussian(
        dtheta_corrected_no_energy, 50, -0.08*fitRangeScale, 0.08*fitRangeScale, 0.03
    )
    h_logE, min_logE, loss_logE, norm_logE = fit_gaussian(
        dtheta_corrected_logE, 50, -0.08*fitRangeScale, 0.08*fitRangeScale, 0.03,
    )
    h_2D, min_2D, loss_2D, norm_2D = fit_gaussian(
        dtheta_corrected_2D, 50, -0.08*fitRangeScale, 0.08*fitRangeScale, 0.03
    )
    print(
        f'No energy: '
        f'mu = {min_no_energy.values["mu"]:.4f} '
        f'+/- {min_no_energy.errors["mu"]:.4f}, '
        f'sigma = {min_no_energy.values["sigma"]:.4f} '
        f'+/- {min_no_energy.errors["sigma"]:.4f}'
    )

    print(
        f'log(E): '
        f'mu = {min_logE.values["mu"]:.4f} '
        f'+/- {min_logE.errors["mu"]:.4f}, '
        f'sigma = {min_logE.values["sigma"]:.4f} '
        f'+/- {min_logE.errors["sigma"]:.4f}'
    )

    print(
        f'2D: '
        f'mu = {min_2D.values["mu"]:.4f} '
        f'+/- {min_2D.errors["mu"]:.4f}, '
        f'sigma = {min_2D.values["sigma"]:.4f} '
        f'+/- {min_2D.errors["sigma"]:.4f}'
    )

    # ============================================================
    # Histograms on continuous test sample
    # ============================================================

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(y_test, bins=100, range=(-0.3, 0.3), histtype='step', density=True, label='Raw')
    ax.hist(dtheta_corrected_no_energy, bins=100, range=(-0.3, 0.3), histtype='step', density=True, label='No energy dependence')
    ax.hist(dtheta_corrected_logE, bins=100, range=(-0.3, 0.3), histtype='step', density=True, label=r'Linear in $\log(E)$')
    ax.hist(dtheta_corrected_2D, bins=100, range=(-0.3, 0.3), histtype='step', density=True, label='2D interpolation')
    xfit = np.linspace(-0.2, 0.2, 100)
    ax.plot(xfit, gaussian(xfit, *min_2D.values), "--")
    ax.set_xlabel(r'Corrected $\Delta\theta/\Delta\theta_{\mathrm{cell}}$')
    ax.set_ylabel('Normalized entries')
    # ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{plotDir}/correction_comparison_test_sample.pdf')
    if debug:
        plt.show()
    plt.close(fig)



if doTraining and useNN:

    #------------------
    # train the regression
    #------------------
    # inputs:
    # (theta_raw - theta_center)/cell_width
    # ecl
    # rcl
    # target: (theta_raw - theta_true)/cell_width
    # such that
    # theta_calib = theta_raw - cell_width*output_NN

    print()
    print('======================================================')
    print('Training the NN')
    print('======================================================')
    print(X_train)

    # Build the NN input features from the raw X columns
    X_train_features = build_nn_features(X_train, nn_features)
    X_test_features = build_nn_features(X_test, nn_features)
    nfeatures = X_train_features.shape[1]
    print(f'NN input features: {nn_features} -> {nfeatures} columns')

    # Convert to 2D PyTorch tensors
    X_train_torch = torch.tensor(X_train_features, dtype=torch.float32)
    y_train_torch = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
    X_test_torch = torch.tensor(X_test_features, dtype=torch.float32)
    y_test_torch = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)

    # Normalize inputs using training sample only.
    # The raw features span very different scales (dtheta_cl ~ O(0.1),
    # e_cl ~ O(10-100) GeV, r_cl ~ O(1000) mm), which otherwise dominates
    # the first-layer pre-activations and prevents the network from
    # learning the dtheta_cl-dependent S-curve signal.
    X_mean = X_train_torch.mean(dim=0)
    X_std = X_train_torch.std(dim=0)
    X_std[X_std == 0] = 1.0
    X_train_torch = (X_train_torch - X_mean) / X_std
    X_test_torch = (X_test_torch - X_mean) / X_std

    if trainNN:
        model = build_model(nfeatures, nn_hidden, nn_dropout)

        X_train_torch = X_train_torch.to(device)
        y_train_torch = y_train_torch.to(device)
        X_test_torch = X_test_torch.to(device)
        y_test_torch = y_test_torch.to(device)
        model = model.to(device)

        # loss function and optimizer; per-event losses, averaged with the
        # event weights (all 1 unless logEWeightPower > 0)
        if (loss_type=='mse'):
            print('Using MSE loss function')
            loss_per_event = nn.MSELoss(reduction='none')  # mean square error
        elif (loss_type=='mae'):
            print('Using MAE loss function')
            loss_per_event = nn.L1Loss(reduction='none')  # mean absolute error
        elif (loss_type=='huber'):
            print(f'Using Huber loss function (delta = {huber_delta})')
            loss_per_event = nn.HuberLoss(delta=huber_delta, reduction='none')
        else:
            raise ValueError(
                f"Unknown loss_type '{loss_type}'. Use 'mse', 'mae' or 'huber'."
            )

        if logEWeightPower > 0:
            w_train, w_test = log_energy_weights(X_train[:, 3], X_test[:, 3])
            n_eff = np.sum(w_train)**2/np.sum(w_train**2)
            print(f'log E event weights (power {logEWeightPower:g}, max {maxEventWeight:g}): '
                  f'range {w_train.min():.3g}-{w_train.max():.3g}, '
                  f'effective training events {n_eff:.0f} of {len(w_train)}')
        else:
            w_train, w_test = np.ones(len(X_train)), np.ones(len(X_test))
        w_train_torch = torch.tensor(w_train, dtype=torch.float32).reshape(-1, 1).to(device)
        w_test_torch = torch.tensor(w_test, dtype=torch.float32).reshape(-1, 1).to(device)

        def loss_fn(y_pred, y_true, w):
            return torch.sum(w*loss_per_event(y_pred, y_true))/torch.sum(w)

        if weight_decay > 0:
            optimizer = optim.AdamW(model.parameters(), lr=learningRate, weight_decay=weight_decay)
        else:
            optimizer = optim.Adam(model.parameters(), lr=learningRate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=lr_schedule_factor,
            patience=lr_schedule_patience
        )

        # Variance of the target = the loss of a model that always predicts
        # the mean. Most of it is irreducible stochastic noise (the intrinsic
        # angular resolution), so the absolute loss is a poor progress metric:
        # R2 = 1 - MSE/Var is the fraction of the variance actually explained.
        var_train = float(np.var(y_train))
        var_test = float(np.var(y_test))
        print(f'Var(y_train) = {var_train:.6g}, Var(y_test) = {var_test:.6g}')

        # Tail diagnostic. If the full RMS is much larger than the fitted core
        # width, then the variance - and therefore both R2 and the MSE loss -
        # is dominated by outliers (upstream conversions, split clusters) that
        # are not predictable from (nu, E, r), rather than by the S-curve bias.
        _, min_raw_core, _, _ = fit_gaussian(y_test, 50, -0.3*fitRangeScale, 0.3*fitRangeScale, 0.1)
        sigma_raw_core = min_raw_core.values['sigma']
        rms_raw = float(np.std(y_test))
        print()
        print('Tail diagnostic on the raw test sample:')
        print(f'  full RMS          = {rms_raw:.6f}')
        print(f'  fitted core sigma = {sigma_raw_core:.6f}')
        print(f'  RMS / core sigma  = {rms_raw / sigma_raw_core:.2f}')
        for nsigma in (3.0, 5.0):
            frac = float(np.mean(np.abs(y_test) > nsigma * sigma_raw_core))
            print(f'  fraction |dtheta| > {nsigma:.0f} core sigma = {frac:.4f}')
        print()

        # do the training

        # hack for mac and gpu
        batch_start = torch.arange(0, len(X_train_torch), batch_size)
        best_mse = np.inf   # init to infinity
        best_weights = None
        history = []
        history_train = []
        history_r2 = []
        history_r2_train = []

        for epoch in range(n_epochs):
            model.train()

            # Shuffle the training batches every epoch
            permutation = torch.randperm(len(X_train_torch), device=device)

            with tqdm.tqdm(batch_start, unit="batch", mininterval=0.5, disable=not showTrainingProgress) as batch_iterator:
                for start in batch_iterator:
                    # take a batch
                    # X_batch = X_train_torch[start:start+batch_size].to(device)
                    # y_batch = y_train_torch[start:start+batch_size].to(device)
                    indices = permutation[start:start+batch_size]
                    X_batch = X_train_torch[indices]
                    y_batch = y_train_torch[indices]
                    w_batch = w_train_torch[indices]
                    # forward pass
                    y_pred = model(X_batch)
                    batch_loss = loss_fn(y_pred, y_batch, w_batch)
                    # backward pass
                    optimizer.zero_grad()
                    batch_loss.backward()
                    # update weights
                    optimizer.step()
                    # print progress
                    if showTrainingProgress:
                        batch_iterator.set_postfix(mse=batch_loss.item())

            # evaluate accuracy at end of each epoch
            # the MSE is computed explicitly (not via loss_fn) so that R2
            # stays meaningful also when training with the MAE loss
            model.eval()
            with torch.no_grad():
                y_pred_test = model(X_test_torch)
                loss_test = float(loss_fn(y_pred_test, y_test_torch, w_test_torch))
                mse_test = float(torch.mean((y_pred_test - y_test_torch) ** 2))

                y_pred_train = model(X_train_torch)
                loss_train = float(loss_fn(y_pred_train, y_train_torch, w_train_torch))
                mse_train = float(torch.mean((y_pred_train - y_train_torch) ** 2))

            history.append(loss_test)
            history_train.append(loss_train)
            if loss_test < best_mse:
                best_mse = loss_test
                best_weights = copy.deepcopy(model.state_dict())

            r2_train = 1.0 - mse_train / var_train
            r2_test = 1.0 - mse_test / var_test
            history_r2.append(r2_test)
            history_r2_train.append(r2_train)

            current_lr = optimizer.param_groups[0]['lr']
            scheduler.step(loss_test)

            # Print epoch information independently of tqdm
            print(
                f"Epoch {epoch:3d}: "
                f"lr = {current_lr:.2e}, "
                f"train = {loss_train:.6g} (R2 = {r2_train:.4f}), "
                f"validation = {loss_test:.6g} (R2 = {r2_test:.4f})"
            )
        # restore model and return best accuracy
        model.load_state_dict(best_weights)
        print(f"Best validation {loss_type.upper()} loss: {best_mse:.6g}")
        if loss_type == 'mse':
            print("RMSE: %.6g" % np.sqrt(best_mse))
        print("Best validation R2: %.4f" % max(history_r2))

        # Bundle the network with its input normalization, so that the same
        # object serves inference here and is what gets exported.
        nn_wrapper = NormalizedRegressor(
            copy.deepcopy(model).cpu(), X_mean.clone(), X_std.clone()
        ).eval()
        predict_nn = make_nn_predictor(nn_wrapper, nn_features, device)

        if exportModels:
            save_nn(nn_wrapper, nn_features, modelFile, onnxFile)

        # Loss on a log scale, plus the explained-variance fraction. On a
        # linear axis the loss looks flat because it is dominated by the
        # irreducible noise floor, not because training has stalled.
        fig, (ax_loss, ax_r2) = plt.subplots(1, 2, figsize=(11, 4.5))

        ax_loss.plot(history_train, label='Train')
        ax_loss.plot(history, label='Test')
        if loss_type == 'mse':
            ax_loss.axhline(var_test, linestyle='--', color='grey',
                            label='Var(y): predicting the mean')
        ax_loss.set_yscale('log')
        ax_loss.set_xlabel('Epoch')
        ax_loss.set_ylabel(f'{loss_type.upper()} loss')
        ax_loss.legend()

        ax_r2.plot(history_r2_train, label='Train')
        ax_r2.plot(history_r2, label='Test')
        ax_r2.set_xlabel('Epoch')
        ax_r2.set_ylabel('$R^2$ (fraction of variance explained)')
        ax_r2.legend()

        fig.tight_layout()
        fig.savefig(f'{plotDir}/training_nn_loss.pdf')
        if debug:
            plt.show()
        plt.close(fig)

    else:
        var_test = float(np.var(y_test))
        nn_wrapper, loaded_features, nn_geometry = load_nn(modelFile)
        check_geometry(nn_geometry, modelFile)
        if list(loaded_features) != list(nn_features):
            raise RuntimeError(
                f'NN in {modelFile} has inputs {loaded_features}, '
                f'but nn_features = {nn_features}'
            )
        predict_nn = make_nn_predictor(nn_wrapper, nn_features, device)

    outputNN = predict_nn(X_test)
    theta_part_test = X_test[:, 4]
    dtheta_calib_test = y_test - outputNN

    # ============================================================
    # Compare the NN correction against the 2D spline baseline on
    # the same test sample. The spline is the benchmark to beat:
    # a flat loss curve only matters if the NN does not reach it.
    # ============================================================

    h_nn, min_nn, loss_nn, norm_nn = fit_gaussian(
        dtheta_calib_test, 50, -0.08*fitRangeScale, 0.08*fitRangeScale, 0.03
    )

    print()
    print('======================================================')
    print('NN vs spline correction on the continuous test sample')
    print('======================================================')
    # R2 of both corrections on the same target, so that the value
    # reported during training can be compared with the spline baseline
    r2_spline = 1.0 - float(np.mean(dtheta_corrected_2D ** 2)) / var_test
    r2_nn = 1.0 - float(np.mean(dtheta_calib_test ** 2)) / var_test

    print(f'Raw (no correction): RMS   = {np.std(y_test):.6f}')
    print(
        f'2D spline:           sigma = {min_2D.values["sigma"]:.6f} '
        f'+/- {min_2D.errors["sigma"]:.6f}, '
        f'R2 = {r2_spline:.4f}'
    )
    print(
        f'Neural network:      sigma = {min_nn.values["sigma"]:.6f} '
        f'+/- {min_nn.errors["sigma"]:.6f}, '
        f'R2 = {r2_nn:.4f}'
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(y_test, bins=100, range=(-0.3, 0.3), histtype='step',
            density=True, label='Raw')
    ax.hist(dtheta_corrected_2D, bins=100, range=(-0.3, 0.3), histtype='step',
            density=True, label='2D interpolation')
    ax.hist(dtheta_calib_test, bins=100, range=(-0.3, 0.3), histtype='step',
            density=True, label='Neural network')
    ax.set_xlabel(r'Corrected $\Delta\theta/\Delta\theta_{\mathrm{cell}}$')
    ax.set_ylabel('Normalized entries')
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{plotDir}/correction_comparison_nn_vs_spline.pdf')
    if debug:
        plt.show()
    plt.close(fig)

    # ============================================================
    # Per-energy-bin comparison of raw / spline / NN, all overlaid.
    #
    # One loop over the cluster-energy bins produces, for each bin,
    # the residual distributions and the mean residual vs nu (the
    # S-shape itself), and collects the fitted core width so that it
    # can be plotted against energy at the end.
    # ============================================================

    comparisons = [
        ('Raw', y_test),
        ('2D spline', dtheta_corrected_2D),
        ('Neural network', dtheta_calib_test),
    ]

    # test residuals for plots made outside this script (plot_raw_spline_nn.py)
    np.savez_compressed(
        resultsFile.replace('angular_resolution_', 'raw_spline_nn_test_').replace('.json', '.npz'),
        nu=nu_test, e_cl=e_test, raw=y_test, spline2D=dtheta_corrected_2D,
        nn=dtheta_calib_test, residualUnit=residualUnit,
        correctionTarget=correctionTarget,
    )

    sigma_vs_e = {label: [] for label, _ in comparisons}
    sigma_err_vs_e = {label: [] for label, _ in comparisons}
    e_centers_used = []

    print()
    print('======================================================')
    print('Fitted core width per cluster-energy bin')
    print('======================================================')

    for j in range(len(energy_bins) - 1):

        emin = energy_bins[j]
        emax = energy_bins[j + 1]
        mask = (e_test >= emin) & (e_test < emax)
        nbin = int(np.sum(mask))

        if nbin < 500:
            print(f'E = {emin:6.1f}-{emax:6.1f} GeV: only {nbin} events, skipped')
            continue

        e_centers_used.append(0.5 * (emin + emax))

        fig, (ax_prof, ax_res) = plt.subplots(1, 2, figsize=(12, 5))

        for label, values in comparisons:

            v = values[mask]

            # Fit range scaled to a tail-insensitive width estimate, so
            # that the raw and the corrected distributions are each
            # fitted over a comparable number of core widths.
            robust_sigma = (np.percentile(v, 75) - np.percentile(v, 25)) / 1.349
            fit_range = 3.0 * robust_sigma
            _, fit_core, _, _ = fit_gaussian(
                v, 50, -fit_range, fit_range, robust_sigma
            )
            sigma_vs_e[label].append(fit_core.values['sigma'])
            sigma_err_vs_e[label].append(fit_core.errors['sigma'])

            ax_res.hist(
                v, bins=80, range=(-0.4, 0.4), histtype='step', density=True,
                label=f'{label} ($\\sigma$ = {fit_core.values["sigma"]:.4f})'
            )

            # mean residual vs nu: flat at zero means the S-shape is gone
            binentries, _ = np.histogram(nu_test[mask], bins=binedges_nu)
            binsum, _ = np.histogram(
                nu_test[mask], bins=binedges_nu, weights=v
            )
            profile = np.full(nbins_nu, np.nan)
            populated = binentries > 0
            profile[populated] = binsum[populated] / binentries[populated]
            ax_prof.plot(
                binx_nu, profile, marker='o', ms=3, linestyle='none', label=label
            )

        ax_res.set_xlabel(
            r'$(\theta_{cl}-\theta_{true})/\Delta\theta_{cell}$'
        )
        ax_res.set_ylabel('Normalized entries')
        ax_res.set_title(f'E$_{{cl}}$ = {emin:.1f} - {emax:.1f} GeV')
        ax_res.legend(fontsize=8)

        ax_prof.axhline(0.0, linestyle='--', color='grey')
        ax_prof.set_xlabel(r'$\nu$')
        ax_prof.set_ylabel(
            r'$\langle(\theta_{cl}-\theta_{true})/\Delta\theta_{cell}\rangle$'
        )
        ax_prof.set_title(f'E$_{{cl}}$ = {emin:.1f} - {emax:.1f} GeV')
        ax_prof.legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(
            f'{plotDir}/comparison_raw_spline_nn_E_{emin:.1f}-{emax:.1f}.pdf'
        )
        if debug:
            plt.show()
        plt.close(fig)

        print(
            f'E = {emin:6.1f}-{emax:6.1f} GeV ({nbin:7d} events): ' +
            ', '.join(
                f'{label} = {sigma_vs_e[label][-1]:.5f}'
                for label, _ in comparisons
            )
        )

    # fitted core width versus cluster energy
    fig, ax = plt.subplots()
    for label, _ in comparisons:
        ax.errorbar(
            e_centers_used, sigma_vs_e[label], yerr=sigma_err_vs_e[label],
            marker='o', mfc='none', capsize=3, label=label
        )
    ax.set_yscale('log')
    ax.set_xlabel(r'$E_{cl}$ [GeV]')
    ax.set_ylabel(r'core $\sigma(\Delta\theta)/\Delta\theta_{cell}$')
    ax.legend()
    fig.tight_layout()
    fig.savefig(f'{plotDir}/core_sigma_vs_energy_raw_spline_nn.pdf')
    if debug:
        plt.show()
    plt.close(fig)

    # plot the normalized theta residuals with the calibrated theta
    mask = (np.abs(X_test[:,1]-energy)<20000000)
    mean = np.mean(dtheta_calib_test[mask])
    std = np.std(dtheta_calib_test[mask])
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.text(0.7, 0.75, 'avg = %f' % mean, transform=ax.transAxes)
    ax.text(0.7, 0.7, 'std = %f' % std, transform=ax.transAxes)
    ax.hist(y_test[mask], 50, (-0.4, 0.4), label='raw', alpha=0.5)
    ax.hist(dtheta_calib_test[mask], 50, (-0.4, 0.4), label='corrected', alpha=0.5)
    ax.set_xlabel('$(\\theta_{cl}^{calib} - \\theta_{true})/\Delta\\theta$')
    plt.legend()
    #if debug:
    plt.show()
    plt.close()

    # this should go in the evaluation part
    # here we could do plots binned in ecl
    # for energy in evaluationFiles.keys():
    #     mask = (abs(X_test[:,3]-energy)<0.001)
    #     mean = np.mean(dtheta_calib_test[mask])
    #     std = np.std(dtheta_calib_test[mask])
    #     fig = plt.figure()
    #     ax = fig.add_subplot(111)
    #     ax.text(0.7, 0.75, 'avg = %f' % mean, transform=ax.transAxes)
    #     ax.text(0.7, 0.7, 'std = %f' % std, transform=ax.transAxes)
    #     ax.hist(dtheta_test[mask], 50, (-2.5/sqrt(energy),2.5/sqrt(energy)), label='raw', alpha=0.5)
    #     ax.hist(dtheta_calib_test[mask],50, (-2.5/sqrt(energy),2.5/sqrt(energy)), label='corrected', alpha=0.5)
    #     ax.set_xlabel('$(\\theta_{cl}^{calib} - \\theta_{true})/\Delta\\theta$')
    #     plt.legend()
    #     #if debug:
    #     plt.show()
    #     plt.close()

    # plot the theta residuals vs true theta
    plt.scatter(theta_part_test, dtheta_calib_test, c ="blue")
    plt.xlabel('$\\theta_{true}$')
    plt.ylabel('$(\\theta_{cl}^{calib} - \\theta_{true})/\Delta\\theta$')
    thetamin = plt.xlim()[0]
    thetamax = plt.xlim()[1]
    imin = 1+int((thetamin-cellEdgeOffset)/cellWidth)
    imax = 1+int((thetamax-cellEdgeOffset)/cellWidth)
    for i in range(imin,imax):
        _theta = cellEdgeOffset + cellWidth*i
        plt.axvline(x = _theta, color = 'black')
    if debug:
        plt.show()
    plt.close()

# ============================================================
# Load pre-trained corrections instead of deriving them
# ============================================================

if loadModels:

    print()
    print('======================================================')
    print('Loading pre-trained corrections')
    print('======================================================')

    correction_no_energy, correction_2D, corrections_payload = load_corrections(
        splineFile
    )

    check_geometry(corrections_payload['geometry'], splineFile)

    if useNN:
        nn_wrapper, nn_features, nn_geometry = load_nn(modelFile)
        check_geometry(nn_geometry, modelFile)
        predict_nn = make_nn_predictor(nn_wrapper, nn_features, device)


# ============================================================
# evaluation - discrete energy samples
#
# The correction models were obtained from the continuous
# training sample.
#
# IMPORTANT:
#   - p_part is used only to identify the true-energy sample
#   - e_cl is used as the energy input to the correction
# ============================================================

if doEvaluation:

    residual_label = (rf'$({angleSymbol}_{{\mathrm{{cl}}}}-{angleSymbol}_{{\mathrm{{part}}}})'
                      rf'/\Delta{angleSymbol}_{{\mathrm{{cell}}}}$')

    print()
    print('======================================================')
    print('Performance on discrete test samples')
    print('======================================================')

    # Note: should check that plots are not spoiled by interactions
    # of photons upstream that modify photon direction ...
    # (easiest would be to generate events with no material upstream)

    # The NN is available if it was trained or loaded in this run
    nn_available = predict_nn is not None
    if not nn_available:
        print('NN not available in this run, evaluating the splines only')

    method_labels = ['Spline (no E dep.)', '2D spline']
    if nn_available:
        method_labels.append('Neural network')

    # resolutions (and uncertainties) per method for the various energy points
    resolution = {label: [] for label in method_labels}
    resolution_error = {label: [] for label in method_labels}
    resolution_q68 = {label: [] for label in method_labels}
    resolution_q68_error = {label: [] for label in method_labels}
    # bias: mean of the Gaussian core and median of the corrected residual
    bias = {label: [] for label in method_labels}
    bias_error = {label: [] for label in method_labels}
    bias_median = {label: [] for label in method_labels}
    bias_median_error = {label: [] for label in method_labels}
    # residual before any correction (its distribution follows the S-curve,
    # so only the mean, median and quantile width are meaningful)
    uncorrected = {'mean': [], 'mean_err': [], 'median': [], 'median_err': [],
                   'resolutions_q68': [], 'resolutions_q68_err': []}

    for energy, filename in evaluationFiles.items():
        _filename = os.path.join(samplesDir, evaluationDir + filename)
        print('Energy:', energy)
        print('Reading file %s' % _filename)
        with uproot.open(_filename) as file:
            if debug:
                print('File contains the following keys:')
                print(file.keys())
            print('Reading tree %s' % treeName)
            events = file[treeName]
            if debug:
                print('Branches of tree %s:' % treeName)
                events.show()
            arr = events.arrays(
                [
                    'MCParticles/MCParticles.momentum.x',
                    'MCParticles/MCParticles.momentum.y',
                    'MCParticles/MCParticles.momentum.z',
                    f'{clusters}/{clusters}.energy',
                    f'{clusters}/{clusters}.position.x',
                    f'{clusters}/{clusters}.position.y',
                    f'{clusters}/{clusters}.position.z',
                ],
                library='np')
            layer_nu, layer_frac, layer_phi = read_layer_columns(
                file, events, arr[f'{clusters}/{clusters}.energy'])
        px_part = np.array([x[0] for x in arr['MCParticles/MCParticles.momentum.x']])
        py_part = np.array([x[0] for x in arr['MCParticles/MCParticles.momentum.y']])
        pz_part = np.array([x[0] for x in arr['MCParticles/MCParticles.momentum.z']])
        e_clusters = arr[f'{clusters}/{clusters}.energy']
        x_clusters = arr[f'{clusters}/{clusters}.position.x']
        y_clusters = arr[f'{clusters}/{clusters}.position.y']
        z_clusters = arr[f'{clusters}/{clusters}.position.z']
        # print(e_cl)
        nentries = len(px_part)
        print('Number of entries: %d' % nentries)

        # particle kinematics
        p_part = np.sqrt(px_part**2 + py_part**2 + pz_part**2)
        theta_part = np.arccos(pz_part / p_part)
        phi_part = np.arctan2(py_part, px_part)

        # find most energetic cluster
        e_cl = np.zeros(nentries)
        theta_cl = np.zeros(nentries)
        phi_cl = np.zeros(nentries)
        r_cl = np.zeros(nentries)
        dtheta_cl = np.zeros(nentries)
        for entry in range(nentries):
            if len(e_clusters[entry]) == 0:
                print(f"Warning: No clusters found for entry {entry}, momentum: {p_part[entry]:.2f} GeV. Skipping this entry.")
                e_cl[entry] = 0
                continue

            emax = np.max(e_clusters[entry])
            imax = e_clusters[entry].argmax()
            # print(imax, emax)

            # e, theta, phi, r of cluster
            e_cl[entry] = e_clusters[entry][imax]
            r_cl[entry] = sqrt(x_clusters[entry][imax]**2 + y_clusters[entry][imax]**2)
            phi_cl[entry] = atan2(y_clusters[entry][imax],x_clusters[entry][imax])
            theta_cl[entry] = atan2(r_cl[entry], z_clusters[entry][imax])
            # print(e_cl[entry], theta_cl[entry], phi_cl[entry])

        # position inside the cell
        dtheta_cl = position_in_cell(theta_cl)

        # Angular residual before correction
        dtheta = (theta_cl - theta_part)/cellWidth
        dphi = phi_cl - phi_part
        de = e_cl - p_part
        layer_dphi = layer_phi_offsets(layer_phi, layer_frac, phi_cl)
        if correctionTarget == 'phi':
            # position in the phi cell and wrapped phi residual (phi cell widths)
            dtheta_cl = position_in_phi_cell(phi_cl)
            dtheta = wrap_angle(phi_cl - phi_part)/phiCellWidth

        # Keep only valid reconstructed clusters. The cluster quantities
        # must be filtered together with the residuals, otherwise they
        # stay misaligned with dtheta (and the entries without a cluster
        # show up as spurious zeros in the histograms below).
        valid = (e_cl > 0)
        report_energy_response(e_cl, p_part, valid)

        if applyEnergyMatchCut:
            matched = energy_match_mask(
                e_cl, p_part, energyMatchNsigma,
                energyResolutionStochastic, energyResolutionConstant
            )
            window = energyMatchNsigma * expected_energy_resolution(
                energy, energyResolutionStochastic, energyResolutionConstant
            )
            print(
                f'Energy-match cut |E_cl/E_true - 1| < {window:.3f} '
                f'({energyMatchNsigma:g} sigma at {energy:g} GeV): '
                f'keeps {np.sum(valid & matched)} of {np.sum(valid)} clusters'
            )
            valid = valid & matched

        dtheta_cl = dtheta_cl[valid]
        dtheta = dtheta[valid]
        dphi = dphi[valid]
        de = de[valid]
        layer_nu = layer_nu[valid]
        layer_frac = layer_frac[valid]
        layer_dphi = layer_dphi[valid]
        e_cl = e_cl[valid]
        r_cl = r_cl[valid]
        theta_cl = theta_cl[valid]
        phi_cl = phi_cl[valid]
        print(f"Number of valid entries: {len(dtheta)}")

        # plot the reconstructed cluster energies
        plt.hist(e_cl,50, label='E = %.1f GeV'%energy)
        plt.legend()
        plt.xlabel('$E_{cl}$')
        if debug:
            plt.show()
        plt.close()

        # plot the generated particle spectra - theta
        plt.hist(theta_part*180/np.pi, 50, label='E = %.1f GeV'%energy)
        plt.legend()
        plt.xlabel('$\\theta_{true}$')
        if debug:
            plt.show()
        plt.close()

        # plot the generated particle spectra - phi
        plt.hist(phi_part, 50, label='E = %.1f GeV'%energy)
        plt.legend()
        plt.xlabel('$\\phi_{true}$')
        if debug:
            plt.show()
        plt.close()

        # plot the reconstructed cluster theta
        plt.hist(theta_cl*180/np.pi,50, label='E = %.1f GeV'%energy)
        plt.legend()
        plt.xlabel('$\\theta_{cl}$')
        if debug:
            plt.show()
        plt.close()

        # plot the theta residuals (cluster-particle)
        # dtheta = (theta_cl - theta_part)/cellWidth
        mean = np.mean(dtheta)
        std = np.std(dtheta)
        #print(mean, std)
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.text(0.75,0.80,'E = %.1f GeV' % energy, transform=ax.transAxes)
        ax.text(0.75,0.75,'avg = %f' % mean, transform=ax.transAxes)
        ax.text(0.75,0.70,'std = %f' % std, transform=ax.transAxes)
        ax.hist(dtheta,50,(-2.5/sqrt(energy),2.5/sqrt(energy)))
        ax.set_xlabel('$(\\theta_{cl}^{raw} - \\theta_{true})/\Delta\\theta$')
        if debug:
            plt.show()
        plt.close()

        # plot the theta residual vs cluster relative offset wrt cell center
        plt.scatter(dtheta_cl, dtheta, c ="blue")
        plt.xlabel('$\\nu$')
        plt.ylabel('$(\\theta_{cl}^{raw}-\\theta_{true})/\Delta\\theta$')
        plt.legend()
        if debug:
            plt.show()
        plt.close()

        # plot the radial depth of the clusters
        plt.hist(r_cl,50, label='E = %.1f GeV'%energy)
        plt.xlabel('$r_{cl}$ [mm]')
        plt.legend()
        if debug:
            plt.show()
        plt.close()

        # plot the theta residual vs cluster relative offset wrt cell center
        nbins = 50
        dnu = 1.0 / nbins
        numin = -0.5
        numax = 0.5

        # ----------------------------------------------------------
        # Apply the corrections determined from the training sample.
        # They are all functions of
        # dtheta_cl = position_in_cell(theta_cl)
        # (and, except for the no-energy spline, of the cluster energy)
        # ----------------------------------------------------------
        corrections_eval = [
            ('Spline (no E dep.)', correction_no_energy(dtheta_cl)),
            ('2D spline', correction_2D(dtheta_cl, e_cl)),
        ]

        if nn_available:
            # p_part/theta_part are MC-only columns that build_nn_features
            # never reads, but are needed to keep the column layout.
            X_eval = np.column_stack((
                dtheta_cl, e_cl, r_cl,
                p_part[valid], theta_part[valid], theta_cl,
                layer_nu, layer_frac, layer_dphi
            ))
            corrections_eval.append(('Neural network', predict_nn(X_eval)))

        # ----------------------------------------------------
        # Gaussian fit of corrected residual
        # ----------------------------------------------------

        # adiust range depending on particle energy
        xmin = -0.6
        if energy<4.5:
            xmin = -0.6
        elif energy<10.:
            xmin = -0.4
        elif energy < 20:
            xmin = -0.3
        elif energy < 50:
            xmin = -0.25
        else:
            xmin = -0.2
        xmin *= fitRangeScale
        xmax = -xmin

        print(
            f"Before correction: "
            f"mean = {np.mean(dtheta):.6f}, "
            f"RMS = {np.std(dtheta):.6f}"
        )
        to_mrad = residualUnit * 1000
        median_raw, median_raw_error = median_with_error(dtheta, q68Bootstrap)
        q68_raw, q68_raw_error = quantile_half_width(dtheta, q68Bootstrap)
        uncorrected['mean'].append(np.mean(dtheta) * to_mrad)
        uncorrected['mean_err'].append(np.std(dtheta) / np.sqrt(len(dtheta)) * to_mrad)
        uncorrected['median'].append(median_raw * to_mrad)
        uncorrected['median_err'].append(median_raw_error * to_mrad)
        uncorrected['resolutions_q68'].append(q68_raw * to_mrad)
        uncorrected['resolutions_q68_err'].append(q68_raw_error * to_mrad)

        # create fig
        fig, ax = plt.subplots()
        ax.hist(dtheta, bins=50, range=(xmin, xmax), histtype='step',
                label='Before correction')

        for label, correction in corrections_eval:

            dtheta_corrected = dtheta - correction

            h, fit, loss, norm = fit_gaussian(
                dtheta_corrected,
                nbins=50,
                xmin=xmin,
                xmax=xmax,
                sigma_initial=0.03
            )
            sigma = fit.values['sigma']
            sigma_error = fit.errors['sigma']
            mu = fit.values['mu']
            mu_error = fit.errors['mu']

            print(
                f"After {label:20s}: "
                f"mu = {mu:.6f} +/- {mu_error:.6f}, "
                f"sigma = {sigma:.6f} +/- {sigma_error:.6f}"
            )

            # convert to mrad
            resolution[label].append(sigma * residualUnit * 1000)
            resolution_error[label].append(sigma_error * residualUnit * 1000)

            q68, q68_error = quantile_half_width(dtheta_corrected, q68Bootstrap)
            print(f"{'':26s}16-84% half width = {q68:.6f} +/- {q68_error:.6f}")
            resolution_q68[label].append(q68 * residualUnit * 1000)
            resolution_q68_error[label].append(q68_error * residualUnit * 1000)

            median, median_error = median_with_error(dtheta_corrected, q68Bootstrap)
            bias[label].append(mu * residualUnit * 1000)
            bias_error[label].append(mu_error * residualUnit * 1000)
            bias_median[label].append(median * residualUnit * 1000)
            bias_median_error[label].append(median_error * residualUnit * 1000)

            ax.hist(dtheta_corrected, bins=50, range=(xmin, xmax),
                    histtype='step', label=label)

            if label == 'Neural network':
                plot_gaussian_fit_check(
                    h, fit, norm,
                    residual_label,
                    f'NN correction, {energy:g} GeV',
                    f'{plotDir}/fit_check_nn_{energy:g}GeV.pdf',
                    quantiles=np.percentile(dtheta_corrected, [16, 84])
                )

        # cosmetics
        ax.set_xlabel(
            residual_label
        )
        ax.set_ylabel('Entries')
        ax.set_title(f'{energy:g} GeV')
        ax.legend()
        fig.tight_layout()
        fig.savefig(f'{plotDir}/angular_resolution_{energy:g}GeV.pdf')
        if debug:
            plt.show()
        plt.close(fig)


    # ========================================================
    # Resolution versus generated particle energy
    # ========================================================
    energies = np.array(list(evaluationFiles.keys()))
    resolution = {k: np.array(v) for k, v in resolution.items()}
    resolution_error = {k: np.array(v) for k, v in resolution_error.items()}
    resolution_q68 = {k: np.array(v) for k, v in resolution_q68.items()}
    resolution_q68_error = {k: np.array(v) for k, v in resolution_q68_error.items()}

    fig, ax = plt.subplots()
    for label in method_labels:
        ax.errorbar(energies, resolution[label], yerr=resolution_error[label],
                    marker='o', mfc='none', linestyle='none', capsize=3,
                    label=label)

    ax.set_xscale('log')
    ax.set_xlabel(r'$E_{\mathrm{part}}$ [GeV]')
    ax.set_ylabel(rf'$\sigma(\Delta{angleSymbol})$ [mrad]')
    ax.legend()
    # ax.grid(True)
    fig.tight_layout()
    fig.savefig(plotDir + 'angular_resolution_vs_log_energy.pdf')
    if debug:
        plt.show()
    plt.close(fig)


    # plot with linear scale and fit

    # --------------------------------------------------------
    # Fit:
    #
    # sigma_theta = a / sqrt(E) (+) c
    # --------------------------------------------------------
    def resolution_function(energy, a, c):
        return np.sqrt(a*a / energy + c*c)

    print()
    print('======================================================')
    print('Angular resolution fit')
    print('======================================================')
    print(r'sigma_theta = a / sqrt(E) (+) c')

    energy_plot = np.linspace(np.min(energies), np.max(energies), 200)
    fit_results = {label: {} for label in method_labels}

    # metric name, keys in the results file, values, errors, plot suffix
    metrics = [
        ('Gaussian core', '', resolution, resolution_error, ''),
        ('16-84% half width', '_q68', resolution_q68, resolution_q68_error, '_q68'),
    ]
    for metric_name, key, metric_res, metric_err, suffix in metrics:
        print(f'--- {metric_name}')
        fig, ax = plt.subplots()
        for label in method_labels:

            res = metric_res[label]
            res_err = metric_err[label]

            # Initial values
            a_initial = res[0] * np.sqrt(energies[0])
            c_initial = res[-1]

            popt, pcov = curve_fit(
                resolution_function,
                energies,
                res,
                sigma=res_err,
                p0=[a_initial, c_initial],
                absolute_sigma=True
            )

            a, c = popt
            a_error, c_error = np.sqrt(np.diag(pcov))

            print(
                f'{label:20s}: '
                f'a = {a:.6f} +/- {a_error:.6f}, '
                f'c = {c:.6f} +/- {c_error:.6f}'
            )

            fit_results[label].update({
                'resolutions' + key: res.tolist(),
                'resolutions' + key + '_err': res_err.tolist(),
                'fitparams' + key: [float(a), float(c)],
                'fitparams' + key + '_err': [float(a_error), float(c_error)],
            })

            line = ax.errorbar(
                energies, res, yerr=res_err,
                marker='o', mfc='none', linestyle='none', capsize=3, label=label
            )
            ax.plot(
                energy_plot, resolution_function(energy_plot, a, c),
                color=line[0].get_color()
            )

        ax.legend(title=r'$a/\sqrt{E}\oplus c$')
        ax.set_xlabel(r'$E_{\mathrm{part}}$ [GeV]')
        ax.set_ylabel(rf'$\sigma(\Delta{angleSymbol})$ [mrad], ' + metric_name)
        # ax.grid(True)
        fig.tight_layout()
        fig.savefig(plotDir + f'angular_resolution_vs_energy_fit{suffix}.pdf')
        if debug:
            plt.show()
        plt.close(fig)

    # bias of the corrected residual (mrad), stored with the resolutions
    for label in method_labels:
        fit_results[label].update({
            'bias': list(bias[label]),
            'bias_err': list(bias_error[label]),
            'bias_median': list(bias_median[label]),
            'bias_median_err': list(bias_median_error[label]),
        })

    fig, ax = plt.subplots()
    ax.errorbar(energies, uncorrected['median'], yerr=uncorrected['median_err'],
                marker='s', mfc='none', linestyle='none', color='grey', label='no correction (median)')
    for label in method_labels:
        line = ax.errorbar(energies, bias_median[label], yerr=bias_median_error[label],
                           marker='o', mfc='none', linestyle='none', capsize=3,
                           label=f'{label} (median)')
        ax.errorbar(energies, bias[label], yerr=bias_error[label], marker='x',
                    linestyle='none', color=line[0].get_color(), label=f'{label} (Gaussian core mean)')
    ax.axhline(0, color='grey', lw=0.5)
    ax.set_xscale('log')
    ax.set_xlabel(r'$E_{\mathrm{part}}$ [GeV]')
    ax.set_ylabel(rf'bias of $\Delta{angleSymbol}$ [mrad]')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(plotDir + 'angular_bias_vs_energy.pdf')
    plt.close(fig)

    save_resolution_fit(
        resultsFile,
        detectorLabel,
        energies,
        fit_results,
        {
            **cellGeometry,
            'evaluationDir': evaluationDir,
            'nn_features': nn_features if nn_available else None,
            'loss_type': loss_type,
        },
        uncorrected=uncorrected,
    )

    #     # with NN correction
    #     fig = plt.figure()
    #     ax = fig.add_subplot(111)

    #     binentries=np.zeros(nbins)
    #     binsum=np.zeros(nbins)
    #     binx = np.zeros(nbins)

    #     ntrain=0
    #     for i in range(len(y_train)):
    #         if (abs(X_train[i][3]-energy)>0.001): continue
    #         ntrain+=1
    #         bin = int((X_train[i][0]-numin)/dnu)
    #         binentries[bin] += 1
    #         binsum[bin] += y_train[i]

    #     for bin in range(nbins):
    #         binx[bin] = numin + dnu/2 + bin*dnu
    #         if binentries[bin]>0:
    #             binsum[bin] /= binentries[bin]

    #     ax.scatter(binx, binsum, c ="blue", label='MC (train sample)')
    #     tck_s = splrep(binx, binsum, s=0.0001)
    #     ax.plot(binx, BSpline(*tck_s)(binx), '-', label=f's=0.0001')

    #     ax.text(0.75,0.70,'E = %.1f GeV' % energy, transform=ax.transAxes)
    #     ax.text(0.75,0.65,'N(train) = %d' % ntrain, transform=ax.transAxes)

    #     binentries=np.zeros(nbins)
    #     binsum=np.zeros(nbins)
    #     binx = np.zeros(nbins)

    #     ntest=0
    #     for i in range(len(y_test)):
    #         if (abs(X_test[i][3]-energy)>0.001): continue
    #         ntest+=1
    #         bin = int((X_test[i][0]-numin)/dnu)
    #         binentries[bin] += 1
    #         binsum[bin] += y_test[i]

    #     for bin in range(nbins):
    #         binx[bin] = numin + dnu/2 + bin*dnu
    #         if binentries[bin]>0:
    #             binsum[bin] /= binentries[bin]

    #     #plt.scatter(dtheta_cl, dtheta/cellWidth, c ="blue")
    #     ax.scatter(binx, binsum, c ="red", label='MC (test sample)')
    #     ax.text(0.75,0.60,'N(test) = %d' % ntest, transform=ax.transAxes)

    #     ax.set_xlabel('$\\nu$')
    #     ax.set_ylabel('$(<\\theta_{cl}^{raw}>-\\theta_{true})/\Delta\\theta$')

    #     ax.legend()
    #     plt.show()


    # # plot the normalised theta residuals vs true theta
    # for energy in evaluationFiles.keys():
    #     mask = (abs(p_part-energy)<0.001)
    #     plt.scatter(theta_part[mask], dtheta_cl[mask], c ="blue")
    #     plt.xlabel('$\\theta_{true}$')
    #     #plt.ylabel('$\\theta_{cl}^{raw}-\\theta_{true}$')
    #     plt.ylabel('$\\nu$')
    #     # overlay cell granularity
    #     thetamin = plt.xlim()[0]
    #     thetamax = plt.xlim()[1]
    #     imin = 1+int((thetamin-cellEdgeOffset)/cellWidth)
    #     imax = 1+int((thetamax-cellEdgeOffset)/cellWidth)
    #     for i in range(imin,imax):
    #         _theta = cellEdgeOffset + cellWidth*(i)
    #         plt.axvline(x = _theta, color = 'black')
    #     plt.show()
