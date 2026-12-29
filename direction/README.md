# Photon direction in the ECAL barrel

Code related to the reconstruction of the photon direction with the EM
calorimeter of ALLEGRO: scripts to study and correct the theta S-curve (bias of the reconstructed cluster polar angle
as a function of the position inside the theta cell) of photon clusters in
the ALLEGRO ECAL barrel, for the LAr/Pb (`LArPb`) and LKr/W (`LKrW`)
variants. Also: the corresponding phi correction, and the regression of the
photon direction without the origin constraint (pointing: theta, phi, z0,
d0).

## Layout

| path | content |
|---|---|
| `*.py` | analysis scripts (described below) |
| `models/` | saved corrections (splines, NN) and direction models, not in git |
| `data/` | datasets for the direction regression (`data/direction/`), not in git |
| `results/` | angular resolution fit results and cached intermediate results, not in git |
| `plots/` | output plots, not in git |
| `setup.sh`, `env.sh` | installation and environment scripts |

## Installation

Make a Python virtual environment with the needed packages (PyTorch, uproot,
scipy, scikit-learn, hist, iminuit, ONNX, ...) the first time with
```
source setup.sh
```

## Usage

Every time you start from a fresh shell, do
```
source env.sh
```
(it also adds `/usr/local/cuda/bin` to the `PATH` if it exists, for the
trainings on GPU), then run the scripts from this folder:
```
python3 <script>.py
```

All scripts are configured by the settings block at the top of the file.
The output paths below are relative to the folder where they run (this one,
or another one: the outputs are written there). The main settings, written
`name = setting('name', default)`, can also be given on the command line
with `--set name=value` (repeated; the value is a Python literal, or a
string), without editing the script, e.g.
```
python3 s-shape-correction-2d.py --set config=LArPb --set doTraining=True --set loadModels=False \
    --set runTag=test --set "nn_features=['nu_sincos', 'logE', 'r_cl', 'theta_cl']"
```
The settings computed from them (e.g. the names of the outputs) follow;
`--help` lists the options, and an unknown setting is an error. The other
command line options are those of `plot_paper.py`, `plot_raw_spline_nn.py`
and `compare_results.py`, and `--samples-dir` (see below) in the scripts that
read the samples. `direction-mlp.py --set featuresOnly=True` and
`direction-transformer.py --set cellsOnly=True` only compute their input
caches.

The scripts are also run by the Snakemake workflow of ALLEGRO
(`workflow/rules/direction.smk`, example configuration
`workflow/config/direction.yaml`): it produces the samples, makes the
folders `paper_<config>/<folder>` that the scripts read, and runs the steps
with the settings of its configuration (see the section "Photon direction"
of `workflow/README.md`). Of the plot scripts of the paper, the workflow runs
`plot_raw_spline_nn.py` after the corrections; `plot_paper.py` and
`compare_results.py`, which compare the two detectors or several runs, are
run by hand on its outputs.

## Input samples

The reconstructed samples of each detector are read from
`<samplesDir>/paper_<config>/`. `samplesDir` is a setting at the top of the
scripts that read the samples; its default, `../../run`, is `fullsim/run` for
a work area with this repository in `fullsim/ALLEGRO`. The command line
option `--samples-dir` overrides it, e.g.
`python3 s-shape-layers.py --samples-dir /path/to/run`.

| sample | directory | content |
|---|---|---|
| training | `training_reconstruction_big` (LArPb), `training_reconstruction_big2` (LKrW) | 300k photons, energy flat in 0.1-105 GeV, theta flat in 40-140 deg, one file `production_reconstruction_particle_gamma.root` |
| evaluation | `clusters_for_angle` | 50k photons per energy (0.3, 0.5, 1, 5, 10, 20, 30, 50, 75, 100 GeV), theta flat in 40-140 deg, files `reconstruction_energy_<MeV>_thetaMinMax_40.0_140.0_particle_gamma.root` |
| training, high energy | `training_reconstruction_0to200_recentered_theta` | 572k photons, 0.1-200 GeV: the 0.1-105 GeV training sample merged with 272k photons flat in 105-200 GeV (same density per GeV), theta flat in 40-140 deg |
| evaluation, high energy | `clusters_for_angle_highE_recentered_theta` | 50k photons at 135 and 180 GeV, theta flat in 40-140 deg; symbolic links in `clusters_for_angle_recentered_theta`, so that they are read with the other energies |

The high-energy samples exist only with the `_recentered_theta`
reconstruction; they were made, for both detectors, with
`utils/runParallel.py` by a production script outside this repository
(simulation deleted after the reconstruction). The commands of the other
samples are in `utils/run_all_chain.sh`.

Variants of the same simulated events reconstructed differently are kept in
directories with a suffix:
- `_logEweights`: logarithmic per-layer weights (the original reconstruction);
- `_recentered_theta`: the sliding-window position window re-centred in
  theta on the barycentre tower (option `recentrePositionWindow` of
  `CreateCaloClustersSlidingWindowFCCee`, k4RecCalorimeter PR #293); this is
  the recommended reconstruction;
- `_recentered` (LArPb only): re-centred in theta and phi
  (`recentrePositionWindowInPhi = True`). Not recommended: for photons
  converted before the calorimeter the window moves in phi towards one of
  the e+e- deposits and the final cluster window loses the other one.

Samples for the direction regression (LArPb), generated with
`utils/generate_displaced_photons.py` (HepMC3 photon gun, through
`utils/runParallel.py --hepmcGun`), energy log-uniform in 0.5-100 GeV,
reconstructed with all the ECAL barrel cells saved
(`ECalBarrelModuleThetaMergedPositioned`):

| sample | directory | content |
|---|---|---|
| surface | `direction_reconstruction` | 1M photons starting at r = 2110 mm, \|z\| < 1900 mm, incidence angles w.r.t. the radial direction uniform and independent of the position (lambda +-65 deg in r-z, alpha +-0.5 rad in r-phi) |
| surface2 | `direction2_reconstruction` | as surface, with \|z\| < 2900 mm |
| vertex | `direction_vertex_reconstruction` | 500k photons from a vertex in \|z\|, r < 500 mm to a point uniform on the ECAL front face (\|z\| < 2900 mm): quasi-projective |
| origin (test) | `clusters_for_angle_allcells` | the evaluation events (vertex at the origin) re-reconstructed with all the cells saved |

The scripts use the sliding-window clusters `AugmentedEMBCaloClusters`
(leading cluster of each event), their shape parameters, and for the
cell-level study their cells `EMBCaloClusterCells`.

**Per-layer quantities need linear per-layer weights.**
The per-layer theta barycentres (`theta_EMB_layer_<i>` shape parameters) are
computed by `AugmentClustersFCCee` with the weights `ecalBarrelThetaWeights` of the
reconstruction steering file. With logarithmic weights (the default
`[-1, 3.0, 3.0, 3.0, 4.25, 4.0, ...]`) they are not the quantities that
enter the cluster position, and the layers with w0 = 3 snap to the cell
centre. Use samples reconstructed with `ecalBarrelThetaWeights = [-1]*11`
for `s-shape-layers.py`, `s-shape-decomposition.py` and for the per-layer
NN inputs of `s-shape-correction-2d.py`.

## Conventions

- Angles and residuals are in units of the theta cell width
  `cellWidth = 0.009817477` rad (= pi/320), the width of the merged cells of
  layers 0 and 2-10. Layer 1 (strips) has cells 4 times narrower; the
  per-layer studies use the cell width of each layer.
- Cell edges follow the k4geo segmentation: `offset_theta` is the centre of
  fine cell 0, so the merged-cell edges are at
  `cellOffset - cellWidth/8 + n*cellWidth`. `nu` is the position inside the
  cell, in [-0.5, 0.5), 0 at the cell centre.
- Resolution: two estimators are computed for each energy and method,
  the width of the Gaussian core of the residual, fitted iteratively in
  mu +/- 2.5 sigma (`resolutions`, `fitparams` in the results files), and
  half of the range between the 16% and 84% quantiles, with a bootstrap
  uncertainty (`resolutions_q68`, `fitparams_q68`). The corrected
  residuals are not Gaussian (narrower peak, wider tails), so the fitted
  sigma depends on the fit window, while the quantile width does not.
- Bias: the mean of the Gaussian core (`bias`) and the median (`bias_median`,
  bootstrap uncertainty) of the corrected residual, in mrad, per method;
  the results files also contain the statistics of the uncorrected residual
  (`uncorrected`). R^2 and the loss are dominated by a few
  far outliers and are not good indicators on these samples.

## Scripts

### `s-shape-correction-2d.py` - S-curve corrections

Derives and evaluates the corrections of the cluster theta:

- 1D spline S(nu), energy independent
- 2D interpolation S(nu, log E)
- neural network (MLP) regression of the residual, with selectable inputs

Main settings:

| setting | meaning |
|---|---|
| `config` | `'LArPb'` or `'LKrW'` |
| `correctionTarget` | `'theta'` (default) or `'phi'`: azimuthal correction, with the residual wrapped to (-pi, pi] in units of the phi cell width (2 pi/768), nu on the phi tower grid, per-layer inputs `dphi_L<i>` (wrapped phi_L - phi_cl); outputs get the suffix `_phi` |
| `doTraining` | derive the corrections on the training sample |
| `loadModels` | read previously saved corrections instead of training |
| `doEvaluation` | evaluate on the discrete-energy samples and fit the resolution vs energy |
| `useNN` | include the neural network |
| `nn_features` | NN inputs, see below |
| `loss_type`, `huber_delta`, `learningRate`, `n_epochs`, `batch_size` | NN training |
| `runTag` | suffix for models, results and plots of an experiment, so that the reference ones are not overwritten (`''` = reference) |
| `sampleTag` | variant of the input samples, appended to the training and evaluation directory names (e.g. `'recentered'`; `''` = standard) |
| `highEnergy` | train on the 0.1-200 GeV sample (`training_reconstruction_0to200`) and evaluate also at 135 and 180 GeV; use it with its own `runTag` (the final models use `recentered_theta_layers_0to200`) |
| `trainNN` | with `doTraining = True`, `False` loads the NN from the model file instead of training it, to remake the training-sample plots of an existing model |
| `applyEnergyMatchCut` | MC-truth cut removing photons that interacted upstream |
| `randomSeed` | seeds the train/test split and the NN initialisation |

NN inputs (`nn_features`):

| name | input |
|---|---|
| `nu_sincos` | sin and cos of 2 pi nu of the cluster |
| `nu` | nu of the cluster (no continuity constraint at the cell edges) |
| `logE` | log of the cluster energy |
| `r_cl` | cluster transverse radius (shower depth) |
| `theta_cl` | cluster theta (incidence angle) |
| `nu_sincos_L<i>` | sin and cos of 2 pi nu of the barycentre of layer i, in units of that layer's cell width |
| `efrac_L<i>` | fraction of the cluster energy in layer i |
| `dphi_L<i>` | phi_L - phi_cl (wrapped) of layer i, in units of the phi cell width (default inputs for `correctionTarget = 'phi'`, with `efrac_L<i>`, all layers) |

The per-layer inputs are refused for configurations without linear
per-layer weights (`linearLayerWeights`). Example, adding layers 2-10:

```python
nn_features = ['nu_sincos', 'logE', 'r_cl', 'theta_cl']
nn_features += [f'nu_sincos_L{i}' for i in range(2, 11)] + \
               [f'efrac_L{i}' for i in range(2, 11)]
```

Outputs:

- `models/corrections_splines_<config>[_phi][_<runTag>].json`: splines
- `models/correction_nn_<config>[_phi][_<runTag>].pt` and `.onnx`: NN
- `results/angular_resolution_<config>[_phi][_<runTag>].json`: resolution vs
  energy and fit parameters for each method, input of `plot_paper.py`
- `results/raw_spline_nn_test_<config>[_phi][_<runTag>].npz` (only with
  `doTraining = True`): residuals of the test part of the continuous sample
  (nu, E_cl, raw, 2D spline, NN), input of `plot_raw_spline_nn.py`
- `plots/<config>[_phi][_<runTag>]/`: plots

The saved corrections store the cell geometry and the NN input names; loading
corrections derived with a different geometry is refused.

Typical uses:

```python
# train and evaluate
doTraining = True;  loadModels = False
# evaluate saved corrections only
doTraining = False; loadModels = True
```

To compare NN inputs, train each variant with its own `runTag` and the same
`randomSeed`, so that all of them use the same train/test split.

### `s-shape-layers.py` - S-curves layer by layer

Energy-integrated S-curve of the theta barycentre of each layer, with nu and
the residual in units of the layer cell width, plus the S-curve of the
cluster theta. Prints a table per layer (S(0), zero crossing, amplitude,
fraction of clusters exactly at the cell centre).

Settings: `config`, `sample` (`'training'` or `'evaluation'`; the latter
merges all energies), `minEnergyFraction` (layers with less energy are
skipped).

Plots: `plots/<config>/layers/` (training) or
`plots/<config>/layers_evaluation/`.

### `s-shape-decomposition.py` - cluster S-curve as a sum of layers

Since the cluster position is the linear energy-weighted mean of the cell
positions, to first order

```
theta_cl - theta_true ~ sum_L w_L (theta_L - theta_true),   w_L = f_L r_L / sum_K f_K r_K
```

with f_L the energy fraction, r_L the radius and theta_L the barycentre of
layer L. The script computes the contribution of each layer to the cluster
S-curve in groups of energy, compares the sum with the cluster S-curve, and
prints the share of each layer.

Settings: `config`, `sample`, `energyGroups` (plus one group per energy
for the evaluation sample if `perEnergyGroups`), `clusterPosition`. The
layer radii are the geometric mid-radii from
`scurve_common.layerRadiusEdges` (the same for LArPb and LKrW); a fit to
the data (r_cl = sum_L f_L r_L) is printed as a cross-check.

The relation holds only if the cluster position and the layer barycentres
use the same cells. The stored cluster position uses the sliding-window
position window, the layer barycentres all the cluster cells, so below a few
GeV it fails for the stored position. `clusterPosition = 'allcells'`
replaces the stored position by the linear barycentre of all the cluster
cells, read from the cache of `s-shape-cells.py` (evaluation sample, run
that script first): the decomposition then closes at all energies.
`decomposition_closure.pdf` shows, vs energy, the S-curve amplitudes of the
position and of the sum of the layers and the width of their per-event
difference.

Plots: `plots/<config>/decomposition_<sample>[_<sampleTag>][_allcells]/`.

### `s-shape-cells.py` - cell-level study of the cluster position

From the cells of the leading cluster:

- recomputes the linear barycentre of all the cluster cells (final 9x17
  tower window);
- finds the 5x11 position window of `CreateCaloClustersSlidingWindowFCCee`
  that reproduces the stored cluster position, and its offset dT (in theta
  towers) with respect to the tower of the cluster position;
- computes the position from the 5x11 window re-centred on the tower of the
  barycentre (iterated);
- compares the three position definitions (stored, re-centred, all cells)
  after a per-energy S-curve correction derived on half of the events and
  applied to the other half.

Settings: `config`, `sample`, `posT`/`posP` (position window),
`maxRecentringIterations`, `splitEnergies` (energies for which the S-curve is
split by dT). The window geometry must match the sliding-window
configuration of the reconstruction (`StandardSize`).

Per-energy results are cached in `results/cells_<config>_<sample>[_<sampleTag>]/`
(delete them to recompute); plots in `plots/<config>/cells_<sample>[_<sampleTag>]/`.
The first run over the full evaluation sample takes about one hour.

### `scurve_common.py` - shared module

Geometry (cell width and edges, theta merging per layer, layer radii),
`position_in_cell()`, the input file lists
(`input_files(config, sample, sampleTag, highEnergy)`), the readers
`read_sample()` and `Sample`, used by the other study scripts, and
`reconstruction_settings()`, which reads from the `configuration_metadata`
of a file the settings of the clustering, of its tower tool and of
`AugmentClustersFCCee` that produced a cluster collection.

### `s-shape-layer-fit.py` - parametrisation of the per-layer S-curves

Fits the S-curve of each layer, r_L(nu_L) = (theta_L - theta_true)/W_L as a
function of the position nu_L of the layer barycentre in its cell, with
sine harmonics whose coefficients depend on log E_cl (piecewise linear
between energy nodes) and optionally |cos theta|, with a small ridge
regularisation. Models can use different harmonics per layer, different
variables per harmonic, and leave some layers uncorrected.
Several models are fitted on the training sample and compared on the
evaluation sample by the S-curve that remains after the correction
(with its statistical floor). The coefficients of `chosenModel` are written
to `results/layer_scurve_<config>[_<sampleTag>][_0to200].json`, to
correct the per-layer barycentres as theta_L,corr = theta_L - W_L r_L, e.g.
with the option `thetaLayerCorrectionFile` of `AugmentClustersFCCee`. Only
sine terms are written: the theta cells are symmetric around pi/2, and
theta -> pi - theta flips the sign of nu_L and of the bias. Needs linear
per-layer weights.

The JSON file also contains the `geometry` that fixes nu_L (`grid_size_theta`
and `offset_theta` of the segmentation, checked by `AugmentClustersFCCee`)
and the `reconstruction` settings of the clusters it was derived from, read
from the `configuration_metadata` of the training file and checked to be the
same in the evaluation files: clustering algorithm and properties (windows,
thresholds, re-centring), tower tool, Augment properties and key4hep stacks.
The parametrisation is valid only for clusters reconstructed the same way.

Settings: `config`, `sampleTag` (`''` or `'recentered_theta'`) and
`highEnergy`: fit on the 0.1-200 GeV training sample, with a last energy
node at 200 GeV (otherwise the amplitudes are constant above 105 GeV); the
evaluation samples include 135 and 180 GeV where present. Chosen model
(`n6_nocos_skip910`): sine harmonics 1-4 in layers 2-3 and 1-2 in layers 1,
4-8, amplitudes piecewise linear in log E_cl with nodes 0.3, 1, 3, 10, 30,
105 (and 200) GeV, layers 9-10 not corrected. The file on
`https://fccsw.web.cern.ch/fccsw/filesForSimDigiReco/ALLEGRO/ALLEGRO_o1_v03/`
is `layer_scurve_LArPb_recentered_theta.json` (= the local
`layer_scurve_LArPb_recentered_theta_0to200.json`, 0.1-200 GeV training,
since 2026-11-20; the 0.1-105 GeV version had the same name). The
parametrisation for the standard (not re-centred) clusters,
`layer_scurve_LArPb.json`, exists only locally and only for 0.1-105 GeV:
there is no standard 105-200 GeV sample.

As an alternative the script also builds a smoothed table of the S-curve
on a grid in (nu, energy node, |cos theta| node), from kernel-weighted means
in nu bins smoothed with a periodic cubic spline, applied with bilinear
interpolation (`table*` settings, output
`results/layer_scurve_table_<config>.json`). Profiles with too little
statistics are set to zero (no correction).

Plots in `plots/<config>/layer_fit[_<sampleTag>][_0to200]/`: `layer_scurve_data_vs_models.pdf`
(measured S-curves with the fit and the table), `layer_scurve_correction_*`
(before/after), `layer_scurve_models.pdf` and `layer_scurve_fit_vs_table.pdf`
(remaining S-curve per layer).

### `s-shape-recentring.py` - effect of re-centring the position window

Compares, energy by energy, the same evaluation events reconstructed in
different ways (`clusters_for_angle`, `_recentered`, `_recentered_theta`;
the variants that do not exist are skipped, the first is the reference):
- cluster theta: raw residual theta_cl - theta_true, S-curve, and the 16-84%
  half width of the raw residual vs energy;
- cluster energy: response E_cl/E_true (median, mean, Gaussian core,
  16-84% half width, fraction below 0.9 and 0.8) and the per-event change
  of E_cl with respect to the reference (events matched by the true theta).

Plots in `plots/<config>/recentring/` (`residual_*`, `scurve_*`,
`energy_response_*`).

### `plot_paper.py` - detector comparison plots

Overlays the resolution vs energy from several result files, e.g. the
angular resolution of LArPb and LKrW:

```bash
python3 plot_paper.py \
    --json results/angular_resolution_LArPb.json \
    --json results/angular_resolution_LKrW.json \
    --method "Neural network" \
    --outdir plots -o angular_resolution_comparison.pdf
```

Two plots are written, `<name>_fit.pdf` with the fitted a/sqrt(E) (+) c
curves and `<name>_nofit.pdf` with the points only.

Options: `--json`/`--label` (repeat per detector; the label defaults to the
one stored in the file), `--method` (correction method, angular-resolution
files), `--metric` (`gauss` or `q68`, see Conventions, or `bias` /
`bias_median` to plot the bias, without fit), `--collection` (cluster
collection, energy-resolution files), `--outdir`, `-o`, `--style`
(`default` or `allegro`), `--info` (ALLEGRO style only: text in the top-left
corner, `\n` starts a new line; default "Single photons, ECAL barrel").

With `--style allegro` (fit curves solid / dashed / ..., grid in x and y)
the plots follow the ALLEGRO plot style of `../plot_style` (or of
`allegro_style` in the `PYTHONPATH`). For
energy-resolution files a noise term compatible with zero (|b| < 0.0005) is
left out of the legend. For the energy resolution, the script
`../mva_cluster_calibrations/plot_paper.py` (same JSON files, same style and
`--emin`) is the reference: see "Paper plots in the ALLEGRO style".

### `plot_raw_spline_nn.py` - raw / spline / NN in energy bins

ALLEGRO-style version of the `comparison_raw_spline_nn_E_<emin>-<emax>.pdf`
plots of `s-shape-correction-2d.py`, one figure per panel: residual
distributions with the Gaussian core sigma (`*_residual.pdf`) and mean
residual vs nu (`*_profile.pdf`). Reads the `raw_spline_nn_test_*.npz` file;
options `--npz`, `--label`, `--emin`/`--emax` (default 22-33 GeV) or
`--all` (the 0-110 GeV bins of 11 GeV of the main script),
`--range`, `--info`, `--outdir` (default `plots/allegro_style`), `-o`.
The core sigma is fitted with `scipy.optimize.curve_fit` (same window and
bins as the main script, which uses iminuit): within 1-3%.

### Paper plots in the ALLEGRO style

From this folder, with the venv active:

```bash
# theta resolution, final configuration (theta-only re-centring + per-layer NN
# trained on 0.1-200 GeV), 1-180 GeV
python plot_paper.py --style allegro --metric q68 \
    --json results/angular_resolution_LArPb_recentered_theta_layers_0to200.json \
    --json results/angular_resolution_LKrW_recentered_theta_layers_0to200.json \
    --outdir plots/allegro_style -o comparison_theta_barrel_final_0to200_q68.pdf
# phi resolution, NN trained on 0.1-200 GeV
python plot_paper.py --style allegro --metric q68 \
    --json results/angular_resolution_LArPb_phi_recentered_theta_layers_0to200.json \
    --json results/angular_resolution_LKrW_phi_recentered_theta_layers_0to200.json \
    --outdir plots/allegro_style -o comparison_phi_barrel_nn_0to200_q68.pdf
# energy resolution of the calibrated clusters, 1-180 GeV, with ../mva_cluster_calibrations/plot_paper.py:
# LAr/Pb from the results of the workflow (<outdir>/mva/data/calibration_with_fitparams.json, MVA calibration
# trained on 0.1-200 GeV and evaluated at 0.3-180 GeV), LKr/W from an output of test_calibration.py of the same
# kind (<lkrw_json>, e.g. EMB_calo_topo_wo_noise_LKrW_with_fitparams.json, not in the repository); --emin drops
# the points below 1 GeV and fits again a/sqrt(E) (+) c. One plot per call: --no-fit for the one without the
# fitted curves.
A=../mva_cluster_calibrations
for fit in fit nofit; do
  python $A/plot_paper.py --style allegro --collection EMBCaloClusters --emin 1 $([ $fit = nofit ] && echo --no-fit) \
      --json <outdir>/mva/data/calibration_with_fitparams.json --label "LAr/Pb" \
      --json <lkrw_json> --label "LKr/W" \
      --outdir plots/allegro_style -o energy_resolution_caloclusters_barrel_Emin1_$fit.pdf
done
# raw / 2D spline / NN in all the 11 GeV bins (needs the .npz, see below)
python plot_raw_spline_nn.py --all --label "LAr/Pb" \
    --npz results/raw_spline_nn_test_LArPb_recentered_theta_layers.npz \
    -o comparison_raw_spline_nn_LArPb
python plot_raw_spline_nn.py --all --label "LKr/W" \
    --npz results/raw_spline_nn_test_LKrW_recentered_theta_layers.npz \
    -o comparison_raw_spline_nn_LKrW
# raw / 2D spline / NN at 180-200 GeV, NN trained on 0.1-200 GeV
python plot_raw_spline_nn.py --label "LAr/Pb" --emin 180 --emax 200 \
    --npz results/raw_spline_nn_test_LArPb_recentered_theta_layers_0to200.npz \
    -o comparison_raw_spline_nn_LArPb_0to200
python plot_raw_spline_nn.py --label "LKr/W" --emin 180 --emax 200 \
    --npz results/raw_spline_nn_test_LKrW_recentered_theta_layers_0to200.npz \
    -o comparison_raw_spline_nn_LKrW_0to200
```

The plots of the models trained up to 105 GeV (evaluated up to 100 GeV) are
made with the same commands and the result files without `_0to200`.

The `.npz` files are written by `s-shape-correction-2d.py` with, at the top
of the script, `config = '<config>'`, `doTraining = True`, `trainNN = False`
(loads the saved NN; the splines are rebuilt, deterministically),
`exportModels = False`, `doEvaluation = False`,
`sampleTag = 'recentered_theta'`, `runTag = 'recentered_theta_layers'` and
`nn_features` = cluster inputs + `nu_sincos_L1..L10` + `efrac_L1..L10`
(and `highEnergy = True`, `runTag = 'recentered_theta_layers_0to200'` for
the 0.1-200 GeV models; the training run of these models already writes it).

### `phi-layers.py` - phi bias layer by layer

Median of phi_L - phi_true per layer and energy, and the cluster bias
compared with the weighted mean of the layers. Plots in `plots/phi/`.

### `position-window-study.py` - size of the position window

Cluster theta and phi from position windows of different sizes (and
re-centred), emulated with the cluster cells and the cache of
`s-shape-cells.py`. Plots in `plots/<config>/position_windows[_<sampleTag>]/`.

### `pointing.py` - photon pointing from the layer barycentres

Straight-line fits of the per-layer barycentres, without the vertex
constraint: (r, z) gives the vertex z0 and the axis polar angle, (r, phi)
the transverse impact parameter d0 and the axis azimuth. Compares layer
weightings, raw and S-curve corrected theta_L (per-layer fit JSON), raw and
bias-subtracted phi_L. Results in `results/pointing.json`, plots in
`plots/pointing/`.

### Photon direction without the origin constraint (`direction-*.py`)

Regression of the photon line from the calorimeter alone, trained on photons
with random incidence angles and tested on the photons from the origin.
The line is described in the local frame of the leading cluster (rotation
around z by phi_cl: X radial at the cluster, Y towards +phi, Z = z) by its
crossing point (Y_ref, Z_ref) of the plane X = r_ref = 2300 mm and its
slopes tY = tan(alpha) = u_Y/u_X, tZ = tan(lambda) = u_Z/u_X. The targets
are the differences from the projective line of the cluster (origin ->
cluster): dY = Y_ref, dZ = Z_ref - r_ref z_cl/rho_cl, tY,
dtZ = tZ - z_cl/rho_cl. theta, phi, z0 and d0 follow from the closest
approach to the beam axis. Sketch: `direction-frame-sketch.py`.

Order of the steps: `direction-data.py` (for each sample and cell set) ->
`direction-mlp.py` (also writes the per-layer feature cache that the
transformer needs) -> `direction-transformer.py` ->
`direction-origin-test.py` -> `direction-summary-plots.py`.

#### `direction_common.py` - shared module

Local frame and targets (`targets`), per-layer linear barycentres and
widths in the local frame (`layer_features`: f, Y, dZ = Z - X cot(theta_cl),
sY, sZ), the weighted straight-line fit of the barycentres (`line_fit`:
layers 1-10 with f > 0.01, weights f, Y and dZ vs X, evaluated at r_ref),
the MLP inputs (`make_inputs`, with the per-layer position in the theta cell
if `layerNu`), the signs of inputs and targets under z -> -z, the
conversion to z0, d0, theta (`line_to_beam`) and the residuals.

#### `direction-data.py` - datasets

Reads the reconstructed samples and writes, per event, the truth (start
point, direction, energy), the leading cluster (energy, position) and the
cells within +-`cellWindow` (0.25 rad) in theta and phi of the cluster
(position, energy, layer, theta and module indices), stored flat with
per-event offsets. Settings: `sample` (`'surface'`, `'mix'` = surface2 +
vertex with a per-event `source` 0/1, `'origin'`), `cellSource` (`'all'` =
all the ECAL barrel cells, `'cluster'` = the cells of the cluster, final
9x17 window). Output `data/direction/<config>_<sample>[_clustercells].npz`
(~9 GB for 1M events with all cells).

#### `direction-mlp.py` - line fit and MLP

Baseline line fit, and an MLP (SiLU 256x3, Huber loss) on the per-layer
features, the cluster features (log E, cot theta, sin/cos 2 pi nu in theta
and phi, log of the cell energy sum) and the line-fit result, predicting the
correction to the line fit (targets scaled by the 16-84% half width of
truth - fit). Split 80/10/10 with `randomSeed`, early stopping on the
validation loss. Settings: `sample`, `cellTag` (`''` = all cells,
`'_clustercells'`), `layerNu` (per-layer sin/cos 2 pi nu_L, needed for
projective photons), `augmentZReflection` (mirror z -> -z half of each
batch), `trainSources` (e.g. `(0,)` = train/validate on surface2 only; the
test uses all sources), `runTag`. Outputs: model
`models/direction_mlp_<config>_<sample><cellTag><runTag>.pt`, test
tables `results/direction_mlp_<...>.txt`, plots
`plots/<config>/direction/resolution_mlp*`, `loss_mlp*`; feature cache
`data/direction/<config>_<sample><cellTag>_layers[_nu].npz`.

#### `direction-transformer.py` - transformer on the cells

Transformer encoder (6 blocks, d_model 128, 8 heads) on the `nCells` (384)
most energetic cells of the all-cells dataset, as an unordered set of
tokens: position (X - r_ref, Y, dZ) in the local frame, log and linear
E_cell/E_cl, plus a learned embedding of the layer. One global token with
the cluster features and the line fit of the MLP; its output gives the
correction to the line fit (same targets, split and scaling as the MLP).
Needs the feature cache of `direction-mlp.py` with `cellTag = ''`; the cell
tokens are cached in `data/direction/<config>_<sample>_cells<nCells>.npz`.
About 9 min/epoch on GPU, 20 epochs. Same settings `layerNu`,
`augmentZReflection`, `trainSources`, `runTag` as the MLP. Outputs: model
`models/direction_transformer_<config>_<sample><runTag>.pt`, tables and
test predictions in `results/direction_transformer_<...>.txt` /
`_pred.npz`, `loss_transformer*` plot.

#### `direction-origin-test.py` - test on photons from the origin

Applies the line fit and the models listed in `models` (MLP) and
`transformers`, each on the cells it was trained on, to the `origin`
datasets: per energy, median and 16-84% half width of the four line
parameters, of theta and phi of the direction and of z0 and d0 (truth 0),
and the theta and phi bias vs theta at high energy. The models do not know
that the photons come from the origin. Output
`results/direction_origin_<config>.txt`, plots in
`plots/<config>/direction/`.

#### `direction-summary-plots.py` - summary figures

q68 of theta, phi, z0 and d0 vs energy for the approaches listed in
`approaches`, read from the tables of `direction-origin-test.py`, with the
resolution with the origin constraint (final S-curve NN, from
`angular_resolution_<config>[_phi]_recentered_theta_layers.json`) as
reference for theta and phi. Output
`plots/<config>/direction/summary_{theta,phi,z0,d0,all}.{pdf,png}` and
`summary_bias.{pdf,png}` (median bias of theta, phi, z0, d0 vs energy).

#### `direction-attention.py` - what the transformer heads look at

For a trained transformer (`runTag`, `source`, energy ranges and number of
events at the top of the script): re-runs the encoder by hand keeping the
attention weights of every block and head, and measures where the cells and
the global token look (global token, own cell, same layer, distance in
X/Y/Z, energy of the keys, effective number of keys; attention of the global
token per layer and per energy rank), plus the loss increase when each head
is zeroed (ablation). Output
`results/direction_attention_<config>_<sample><runTag>.txt` and
`plots/<config>/direction/attention<runTag>_{cells_energy,cells_uniform,global,ablation}_E*.{pdf,png}`.

#### `direction-frame-sketch.py` - sketch of the frame

Drawing (not to scale) of the local frame and of the line parameters:
transverse and X-Z views. Output `plots/direction_frame.{pdf,png}`.

### `phi-resolution.py` - azimuthal resolution and bias

Resolution (16-84% half width and Gaussian core, with a/sqrt(E) (+) c fits)
and bias (median and Gaussian core mean) of phi_cl - phi_true from the
stored cluster position, without corrections, for both detectors and for
the standard and `_recentered_theta` evaluation samples. Results in
`results/phi_resolution.json`, plots in `plots/phi/`.

### `compare_results.py` - resolution tables

Prints the angular resolution vs energy for several runs of
`s-shape-correction-2d.py`, with the change with respect to the first one,
and the a/sqrt(E) (+) c fit parameters:

```bash
python3 compare_results.py --config LArPb --metric q68 \
    --tags ref_linw layers recentered_ref recentered_layers
```


## Author
Giovanni Marchiori (APC Paris), giovanni.marchiori@cern.ch
