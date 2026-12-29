# ALLEGRO workflow with Snakemake

This directory contains a [Snakemake](https://snakemake.readthedocs.io) workflow for the production of the ALLEGRO
samples (event generation, simulation, reconstruction) and of the calibration files they need. It is meant to
replace, step by step, `utils/runParallel.py` and `utils/run_all_chain.sh`:

- each step is a rule that produces files from other files, so that the dependencies between the steps are explicit
  and only the missing or outdated outputs are produced again;
- the jobs are scheduled by Snakemake on the available cores and memory (and later on a batch system), instead of the
  job splitting and the pool of processes of `runParallel.py`;
- the samples are described in a configuration file instead of command-line options and flags in the scripts.

Status: the generation, simulation, reconstruction and merging of the samples, the sampling fractions and
the upstream/downstream corrections, the neighbour and noise maps, the X0 plots, the GDML file and the
calibration xml files, the training and evaluation of the MVA calibration and of the photon ID of the clusters, and
the S-curve corrections and the regression of the photon direction (`ALLEGRO/direction`) are implemented. The jobs run on the local machine or on HTCondor (e.g. lxplus).

A step-by-step introduction, from a first test to productions on HTCondor, is in [TUTORIAL.md](TUTORIAL.md).

## Setup

Once:

```bash
cd ALLEGRO/workflow
./setup.sh
```

This creates a Python virtual environment `.venv` with Snakemake and its plugin to submit the jobs to HTCondor
(`snakemake-executor-plugin-htcondor`). Snakemake uses its own Python (an LCG Python 3.13
from cvmfs by default, another one can be given as argument of `setup.sh`), independent of the Key4hep stack.

The software used by the jobs is the one set up by `env.sh` in the directory of the local packages (`basedir` in the
configuration, by default the parent directory of the ALLEGRO repository), i.e. the same as when running
`source env.sh` by hand. `run.sh` starts Snakemake in a clean environment, and every job sources `env.sh` itself
(this takes ~2 s), as it will have to do on a batch system. So it does not matter whether `run.sh` is called from a
fresh shell or from a shell with the stack already set up.

## Usage

From the directory where the outputs should go (e.g. `run/`):

```bash
# show what would be done (dry run)
../ALLEGRO/workflow/run.sh -n --configfile ../ALLEGRO/workflow/config/chain.yaml
# produce all the samples of the configuration
../ALLEGRO/workflow/run.sh --configfile ../ALLEGRO/workflow/config/chain.yaml
# produce only some outputs (the targets come before the options taking several values, e.g. --configfile)
../ALLEGRO/workflow/run.sh results/clusters/reco/gamma_E10000_th90.root --configfile ../ALLEGRO/workflow/config/chain.yaml
# change some values of the configuration from the command line
../ALLEGRO/workflow/run.sh --configfile my_samples.yaml --config outdir=paper_LArPb
# produce only the calibration files (no samples): maps, sampling fractions and corrections
../ALLEGRO/workflow/run.sh --config outdir=results 'calibration={targets: [neighbours, noise, sampling, upstream]}'
```

`run_all_chain.sh` is the equivalent of `utils/run_all_chain.sh`: the steps are selected with the same flags at the
top of the script, which writes the configuration of the workflow (`<runname>/log/workflow_config.yaml`) and runs it
(`../ALLEGRO/workflow/run_all_chain.sh -n` for a dry run). The differences with the old script are listed in its
header.

Any Snakemake option can be given to `run.sh` (e.g. `--cores 32`, `--resources mem_mb=200000`, `--keep-going`,
`--rerun-triggers mtime`). By default all the cores are used and the memory of the jobs is limited to 90% of the
memory of the machine.

The status of a run (jobs of each rule done, running, waiting and failed, and the logs of the failed ones) is
printed by `../ALLEGRO/workflow/status.sh`, from the directory where the workflow runs, also while it is running.

`config/config.yaml` contains the defaults; `config/chain.yaml` contains, as an example, the calibration steps and the
samples of the simulation and reconstruction steps of `run_all_chain.sh`, with the description of all the parameters
of a sample.

## Detector

The detector is the compact file `detector` of the configuration (relative to `$K4GEO`, by default ALLEGRO_o1_v03),
simulated with the steering file of FCC-config of the same name and reconstructed with the reconstruction of FCC-config
of `reco: detector_version`. The calibration of the ECAL barrel (sampling fractions, upstream and downstream
corrections, electronics noise) is made with the ECAL barrel included by the detector, `calibration: ecal_barrel_xml`
(compact file without `.xml`, relative to the directory of the detector); the calibration samples are simulated with
the ECAL barrel alone, with the `DectEmptyMaster.xml` of its directory. Snakemake cannot read the detector to find its
ECAL barrel, since `$K4GEO` is known only inside the jobs: it has to be given.

### From ALLEGRO_o1_v03 to ALLEGRO_o2_v01

ALLEGRO_o2_v01 has a straw tube tracker (`STT_o1_v01`) instead of the drift chamber (`DCH_v2`), a longer silicon
wrapper and the HCAL of ALLEGRO_o1_v04 (v04), and the same ECAL barrel and endcaps as ALLEGRO_o1_v03. In the
configuration:

```yaml
detector: FCCee/ALLEGRO/compact/ALLEGRO_o2_v01/ALLEGRO_o2_v01.xml
reco:
  detector_version: o2_v01
  data_files_url: https://fccsw.web.cern.ch/fccsw/filesForSimDigiReco/ALLEGRO/ALLEGRO_o1_v03
calibration:
  ecal_barrel_xml: ../ALLEGRO_o1_v03/ECalBarrel_thetamodulemerged
```

and in the samples with `drop_hits`, `STT_o1_v01` instead of `DCH_v2`. `config/o2_v01.yaml` has these changes for the
samples of `config/chain.yaml`, after which it is given:

```bash
../ALLEGRO/workflow/run.sh --configfile ../ALLEGRO/workflow/config/chain.yaml ../ALLEGRO/workflow/config/o2_v01.yaml \
    --config outdir=chain_o2_v01
```

- `reco: detector_version: o2_v01`: `run_digi_reco.py` of `FCC-config/.../ALLEGRO_o2_v01` (digitization of the straw
  tubes); the simulation uses `SteeringFile_ALLEGRO_o2_v01.py` (from the name of the detector).
- `calibration: ecal_barrel_xml`: the ECAL barrel included by `ALLEGRO_o2_v01.xml` is that of the directory of
  ALLEGRO_o1_v03; without it, the steps that read the ECAL barrel (`calibration_xml`, `ecal_barrel_noise`, the
  calibration samples) look for it in the directory of ALLEGRO_o2_v01 and fail.
- `reco: data_files_url`: the data folder of FCCSW for ALLEGRO_o2_v01 has no models: those not trained by the workflow
  (TRAPPIST, and the MVA calibration and photon ID of the cluster collections not in `mva: clusters` and
  `photonid: clusters`) are those of ALLEGRO_o1_v03. The neighbour and noise maps are made by the workflow
  (`reco: maps: true`).
- The sampling fractions and the upstream and downstream corrections are those of ALLEGRO_o1_v03: they are derived
  from the ECAL barrel alone (the upstream corrections are for the energy lost in the cryostat and in the noble liquid
  in front of the first layer, not in the tracker), which is the same. The MVA calibration and the photon ID should be
  trained again (`mva:` and `photonid:` with `targets: [train, ...]` and `reco: data_from_workflow: [mva, photonid]`),
  since the material in front of the ECAL (tracker) is different.
- The material scan of the tracker alone (`--trackeronly` of `geometry/material_scan.py`) is that of ALLEGRO_o1_v03:
  for another detector only the scans `ecal` and `all` are made.

### Another ECAL barrel (e.g. LKr/W)

`ecal_barrel_replacement: <compact file>` replaces the ECAL barrel of the detector (`calibration: ecal_barrel_xml`)
with another one, e.g. a copy of `ECalBarrel_thetamodulemerged.xml` with another absorber and active material, without
changing k4geo. The rule `detector_compact` writes in `<outdir>/geometry/compact/` a copy of the compact file of the
detector (`<detector>.xml`, with absolute references) that includes a copy of the replacement, and a link to the
`DectDimensions.xml` of the directory of the replaced ECAL barrel. All the steps that load the full detector
(simulation, maps, GDML, material scans, reconstruction) use this copy; the calibration files of the ECAL barrel are
made from the replacement (`geometry/xml/<name>_{calibration,upstream}.xml`), and its electronics noise uses its
active material.
The constants of the reconstruction of FCC-config are those of LAr/Pb, so the calibration chain has to be run and used:

```yaml
ecal_barrel_replacement: /path/to/ECalBarrel_thetamodulemerged_LKrW.xml
calibration:
  targets: [xml, sampling, upstream]
  use: [sampling, upstream]
```

with the MVA calibration and the photon ID trained again (`reco: data_from_workflow: [mva, photonid]`); the models of
TRAPPIST of FCCSW are trained with LAr/Pb. The references of the replacement to other files, if any, are relative to
its own directory. It also works with another detector, e.g. ALLEGRO_o2_v01 with the `calibration: ecal_barrel_xml`
above.

## Running on different machines

The same workflow and the same configuration of the samples can be run on different machines, e.g. on a local
machine with many cores and a GPU, and on lxplus with HTCondor. What changes is:

- where the jobs run: on the local machine by default, on HTCondor with `run.sh --htcondor` (see below);
- a few settings of the machine: the output directories (`outdir`, `sim_outdir`), the threads of the simulation
  jobs, the device of the MVA training. These can be put in a small file given after the configuration of the
  samples: Snakemake merges the configuration files in order, so the second one overrides the values of the first
  (but not those set for single samples, e.g. `threads:` of a sample).

Two examples are in `config/`: `site_local.yaml` (local machine: 8 threads per simulation job, MVA on the GPU) and
`site_lxplus.yaml` (lxplus: 4 threads per job, MVA on CPU, outputs to be put on EOS). Copy and adapt them, e.g.

```bash
# local machine
../ALLEGRO/workflow/run.sh --configfile ../ALLEGRO/workflow/config/chain.yaml site.yaml
# lxplus
../ALLEGRO/workflow/run.sh --htcondor --configfile ../ALLEGRO/workflow/config/chain.yaml site.yaml
```

`setup.sh` has to be run once in each clone of ALLEGRO. The software of the jobs is always the one set up by
`env.sh` of the work area on that machine.

## Running on HTCondor

With `--htcondor` (also through `run_all_chain.sh`) the jobs are submitted to HTCondor, e.g. from lxplus:

```bash
../ALLEGRO/workflow/run.sh --htcondor --configfile my_samples.yaml
```

- The jobs are submitted by Snakemake with its HTCondor plugin (profile `profiles/htcondor`), which keeps up to 1000
  jobs in the queue and submits the next ones as they finish (and requests at most 64 cores per job). The light jobs (copies of scripts, links, small
  compilations, downloads of the Pythia8 and Whizard cards from GitHub, fits and plots of the calibrations:
  `localrules` in the `Snakefile`) run on the submit machine, which must then have access to the network for the
  samples with downloaded cards; the batch nodes do not need it.
- A failed job is submitted again up to twice (`retries` in the profile): on EOS, jobs starting at the same time on
  different nodes can fail to create the same new output directory, which is not yet visible on one of the nodes
  (`FileNotFoundError` in `.snakemake/htcondor/<rule>/*.err`, empty log of the job).
- Snakemake must keep running on the submit machine until the end: on lxplus, run it in a `tmux` session (with a
  renewed Kerberos token, e.g. `k5reauth -f -- tmux new -s workflow`). If it is stopped, running the same command
  again resumes the workflow: the outputs already produced are kept, the incomplete ones are redone.
- The work area with the local packages (`basedir`, where `env.sh` is), the ALLEGRO repository with `.venv`, and
  the output directory must be on a file system shared with the batch nodes (AFS or EOS at CERN, e.g.
  `--config outdir=/eos/user/...`): the jobs read and write the files directly, without transfers, and every job
  sets up the software stack with `env.sh`, as in local runs.
- Resources of the jobs: the number of cores is `threads` (e.g. `threads` of a sample), the memory is `mem_mb`
  (e.g. `sim_mem_mb`, `reco_mem_mb`, `mva: mem_mb`), passed to HTCondor as `request_memory`. The maximum running
  time on lxplus is set by the job flavour, `workday` (8 h) by default; it can be changed for all the jobs or for
  some rules, e.g. `--default-resources "classad_JobFlavour='tomorrow'"` or
  `--set-resources "simulate:classad_JobFlavour='tomorrow'"`. Other submit commands can be added in the same way
  (see the documentation of the plugin).
- The stdout and stderr of HTCondor are in `.snakemake/htcondor/<rule>/` of the working directory; the logs of the
  commands are, as in local runs, in the `logs` directories of the outputs.
- The MVA training runs on CPU by default (`mva: device: cpu`); for a GPU, add `--set-resources mva_train:request_gpus=1`
  and `--config 'mva={device: gpu}'`.

## Rules

Each step is a rule (in `rules/*.smk`, with comments on what it does); Snakemake runs one or more jobs per rule, and
the dry run and the log list the number of jobs of each rule. Local: the rule runs where Snakemake runs, also with
HTCondor (`localrules` in the `Snakefile`).

| rule | file | what it does | local |
|---|---|---|---|
| `generator_card` | `generation.smk` | download (or copy from `cards:`) the Pythia8 or Whizard card of a process | yes |
| `build_pythia8_generator` | `generation.smk` | compile the Pythia8 → HepMC3 program (`scripts/pythia8_hepmc.cc`) | yes |
| `generate` | `generation.smk` | events of one job with Pythia8, displaced photons or the multi-particle gun (HepMC3) | |
| `generate_whizard` | `generation.smk` | events of one job with Whizard (StdHep) | |
| `sim_steering` | `simulation.smk` | ddsim steering file of a sample: that of FCC-config (`sim_steering`), with the detailed shower mode, the crossing angle boost and the hits to drop (`drop_hits`) | yes |
| `simulate` | `simulation.smk` | ddsim simulation of one job (also of the calibration samples, in the ECAL barrel alone) | |
| `build_max_tree_size` | `merge.smk` | compile the ROOT macro that raises the maximum tree size for `hadd` | yes |
| `merge` | `merge.smk` | `hadd` of the simulation or reconstruction files of the jobs of a point | |
| `reco_scripts` | `reconstruction.smk` | copy of the reconstruction scripts of FCC-config for a sample, with its constants | yes |
| `reconstruct` | `reconstruction.smk` | `run_digi_reco.py` on a block of events of the merged simulation | |
| `detector_compact` | `geometry.smk` | compact file of the detector with another ECAL barrel (`ecal_barrel_replacement`) | |
| `gdml` | `geometry.smk` | GDML file of the detector, and numbers of the geometry (`geometry/getGeometryNumbers.py`) for the noise of the ECAL barrel and the event display | |
| `calibration_xml` | `geometry.smk` | compact files of the ECAL barrel for the calibrations | yes |
| `material_scan` | `geometry.smk` | material scan of a part of the detector (`calibration: x0: navigation`: TGeo, which needs DD4hep with AIDASoft/DD4hep#1753, or Geant4) | |
| `material_plots` | `geometry.smk` | X0 plots from the material scans | yes |
| `neighbour_map` | `maps.smk` | neighbour map of a set of calorimeters | |
| `ecal_barrel_noise` | `maps.smk` | capacitances and electronics noise of the cells of the ECAL barrel, for the numbers of the simulated geometry (`gdml`) | |
| `ecal_endcap_noise` | `maps.smk` | capacitances and electronics noise of the cells of the ECAL endcap | |
| `noise_map` | `maps.smk` | noise of each cell of a set of calorimeters | |
| `data_link` | `maps.smk` | links with the names of the maps expected by the reconstruction | yes |
| `reco_data_file` | `data_files.smk` | download of a model (or another file) needed by the reconstruction in the data folder | yes |
| `workflow_data_file` | `data_files.smk` | link in the data folder to a model trained by the workflow (`reco: data_from_workflow`) | yes |
| `sampling_histograms` | `calibration.smk` | energy in the active and passive materials of each layer, for one simulation job | |
| `upstream_energy` | `calibration.smk` | energy in the layers and upstream/downstream of the calorimeter, for one simulation job | |
| `merge_calibration` | `calibration.smk` | merge of the outputs of the two rules above for a point | yes |
| `sampling_fractions` | `calibration.smk` | sampling fraction of each layer for one point (`SF.json`, plots) | yes |
| `sampling_fractions_reference` | `calibration.smk` | the sampling fractions used by the other steps (those of the reference point) | yes |
| `sampling_fractions_study` | `calibration.smk` | sampling fractions vs energy or theta, plots | yes |
| `upstream_fits` | `calibration.smk` | fits of the upstream and downstream energy for one energy | yes |
| `upstream_fit_results` | `calibration.smk` | the fits of all the energies in one file | yes |
| `upstream_corrections` | `calibration.smk` | parameters of the upstream and downstream corrections (`corr_params_1d.json`) | yes |
| `mva_train` | `mva.smk` | training of the MVA calibration of the clusters (ONNX and JSON) | |
| `mva_evaluate` | `mva.smk` | evaluation of the MVA calibration applied in Python (response and resolution, plots) | |
| `mva_evaluate_reco` | `mva.smk` | evaluation of the MVA calibration applied in the reconstruction (response and resolution, plots) | |
| `photonid_train` | `photonid.smk` | training of the photon ID BDT of a cluster collection (ONNX and settings JSON) | |
| `photonid_evaluate` | `photonid.smk` | evaluation of the photon ID (BDT or TRAPPIST) of a cluster collection on an independent sample, with the score computed in the reconstruction (AUC, efficiencies vs energy, plots) | |
| `direction_sample` | `direction.smk` | a file of the samples of the direction scripts: link to the reconstructed file of a point, or `hadd` of several | |
| `direction_layer_fit` | `direction.smk` | parametrisation of the S-curve of each layer (`s-shape-layer-fit.py`) | |
| `direction_correction_{theta,phi}` | `direction.smk` | spline and NN corrections of the S-curve of the cluster theta or phi (`s-shape-correction-2d.py`): models, angular resolution | |
| `direction_raw_spline_nn_{theta,phi}` | `direction.smk` | raw / 2D spline / NN comparison in energy bins, in the ALLEGRO style (`plot_raw_spline_nn.py`) | |
| `direction_data` | `direction.smk` | cells, layer barycentres and truth of the events of a sample (`direction-data.py`) | |
| `direction_features` | `direction.smk` | inputs of the MLP of the direction (`direction-mlp.py` with `featuresOnly`) | |
| `direction_cells` | `direction.smk` | cells of the transformer (`direction-transformer.py` with `cellsOnly`) | |
| `direction_mlp` | `direction.smk` | training of an MLP of the direction (`direction-mlp.py`) | |
| `direction_transformer` | `direction.smk` | training of a transformer of the direction (`direction-transformer.py`, GPU) | |
| `direction_origin_test` | `direction.smk` | the models of the direction on photons from the origin (`direction-origin-test.py`) | |
| `direction_summary_plots` | `direction.smk` | resolution of the approaches vs energy (`direction-summary-plots.py`) | |
| `direction_study` | `direction.smk` | a study of the README of `ALLEGRO/direction` (S-curves, position windows, phi, pointing, attention) | |
| `all` | `Snakefile` | the target of the workflow: all the outputs of the configuration (no command) | yes |

## Outputs

For each sample `<sample>` and point `<point>` (e.g. `gamma_E10000_th90`: particle, energy in MeV, theta in degrees):

| file | content |
|---|---|
| `<outdir>/<sample>/sim/<point>.root` | simulated events of the point (merged) |
| `<outdir>/<sample>/reco/<point>.root` | reconstructed events of the point (merged) |
| `<outdir>/<sample>/reco_scripts/` | reconstruction scripts of FCC-config used for the sample, with the constants of the sample |
| `<outdir>/<sample>/cards/<point>.{cmd,sin}` | Pythia8 or Whizard card used for the point (downloaded from FCC-config, or copied from `cards:`) |
| `<outdir>/<sample>/logs/{gen,sim,reco}/<point>/chunk<n>.log` | logs of the jobs |
| `<outdir>/<sample>/benchmarks/{sim,reco}/<point>/chunk<n>.tsv` | running time and memory usage of the jobs |

The outputs of the single jobs (`<point>/chunk<n>.root`, and the generated events `gen/<point>/chunk<n>.{hepmc3,stdhep}`)
are deleted once merged (the generated events once simulated), unless `keep_chunks` is `true` or
lists the step, e.g. `keep_chunks: [reco]` to keep only the reconstruction files of the single jobs (the merged
simulation is all the reconstruction needs). With `merge_sim: false` in a sample, its simulation is not merged: each reconstruction job reads the simulation file of
one job, deleted once reconstructed unless `keep_chunks` includes `sim` (useful for large samples).
With `sim_outdir: <dir>` the simulation files are written in `<dir>/<sample>/sim`, e.g. on a larger disk, and
`<outdir>/<sample>/sim` is a symbolic link to it. For example, `keep_chunks: [sim, reco]`, `merge_sim: false` and
`sim_outdir: /data/...` keep the simulation of each job on `/data`, to run again the reconstruction with other options
(another sample with `sim_from`) without merging or copying the simulation.
With `merge_reco: false` in a sample, its reconstruction is not merged at all:
its final outputs are the reconstruction files of the single jobs (e.g. for the hepattn preprocessing, which reads
one file per job).
The merged files are checked to have the expected number of events.

## Calibration

The calibration steps are requested in the section `calibration` of the configuration:

- `targets`: the steps to run even if no sample needs them (`gdml`, `xml`, `x0`, `neighbours`, `noise`, `sampling`,
  `upstream`, `sampling_vs_energy`, `sampling_vs_theta`);
- `use`: the results to use in the following steps, instead of the constants written in the scripts of ALLEGRO and
  FCC-config: `sampling` (sampling fractions: used by the upstream corrections, by the noise of the ECAL barrel and by
  the reconstruction) and `upstream` (upstream and downstream corrections: used by the reconstruction). It is empty by
  default, as `useUpdatedCalibrations = False` in `runParallel.py`;
- `sampling`, `upstream`: the samples of the two calibrations, with the parameters of a gun sample (particles,
  energies, theta range, events, seed, ...);
- `sampling_vs_energy`, `sampling_vs_theta`: the samples with which the sampling fractions are computed at several
  energies (at one angle) and at several angles (at one energy), to check that they do not depend on them.

With `reco: maps: true` the reconstruction of the samples takes the neighbour and noise maps from the workflow, which
produces them if they are missing; otherwise they have to be in the data folder already.

A step runs only when a target or another step needs it, and its outputs are in `<outdir>`:

| file | content |
|---|---|
| `geometry/<detector>.gdml` | GDML file of the detector |
| `geometry/<detector>.constants.json` | numbers of the geometry (dimensions, layers, readout segmentation), from the log of the ddsim run that writes the GDML file (`geometry/logs/gdml.log`) and from the compact files: used by the noise of the ECAL barrel and by the event display calodisplay |
| `geometry/xml/<ecal barrel>_{calibration,upstream}.xml` | compact files of the ECAL barrel for the two calibrations |
| `geometry/plots/{x0,lambda,depth}_vs_{costheta,theta}[_pos]_{tracker,ecal,all}.{pdf,png}` | material scans (`geometry/root`: their ROOT files) |
| `data/neighbours_map_*.root` | neighbour maps |
| `data/cellNoise_map_*.root`, `data/noise_capa_ecal{barrel,endcap}/`, `data/*capacitances*.root` | noise maps, electronics noise and capacitances of the cells (made as by `noise_maps/createNoiseMaps.sh`, with the sampling fractions of the workflow with `calibration: use: [sampling]`) |
| `sampling/SF.json` | sampling fractions of the reference point (`calibration: sampling: reference`, by default the last one) |
| `sampling/fractions/<point>/` | sampling fractions (`SF.json`) and plots of each point |
| `sampling/histograms/<point>.root` | histograms of the energy deposited in the layers |
| `upstream/corr_params_1d.json` | parameters of the upstream and downstream corrections |
| `upstream/fit_results.json`, `upstream/fits/<point>.json` | fits of each energy point |
| `upstream/plots/` | plots of the fits |
| `upstream/energy/<point>.root` | energy in the layers, in the cryostat and behind the calorimeter |
| `sampling_vs_{energy,theta}/plots/` | sampling fractions vs energy or theta, fitted with a straight line, for each layer |
| `sampling_vs_{energy,theta}/histograms/<point>.root` | histograms of the energy deposited in the layers |

`data` is the data folder (`reco: data_folder`), with the symbolic links expected by the reconstruction. The files
of the data folder that the workflow does not make (models of the MVA calibration of the clusters, of the photon ID,
of TRAPPIST and of GGTF, crosstalk map) are downloaded from the web site of FCCSW
(`https://fccsw.web.cern.ch/fccsw/filesForSimDigiReco/ALLEGRO/ALLEGRO_o1_v03`, `reco: data_files_url`) when an option
of the reconstruction of a sample needs them (`--calibrateClusters`, `--runPhotonID`, `--runTRAPPIST`,
`--runTrkFinder`, `--addCrosstalk`); files already there, e.g. a new MVA calibration copied in the data folder, are
not downloaded again. With `reco: data_from_workflow: [mva, photonid]` the models of the MVA calibration and of the
photon ID are instead those trained by the workflow (see below): the data folder has links to them, and the
reconstruction of the samples using them waits for the training, and is run again when the models change. The logs and
the benchmarks of the jobs are in the `logs` and `benchmarks` directories of `geometry`, `data`, `sampling`,
`upstream` and `sampling_vs_{energy,theta}`.

Nothing is modified in k4geo, FCC-config or ALLEGRO: the calibration xml files are written in `geometry/xml`
(`write_calibration_xml.py --outdir ... --no-update`), the constants of the reconstruction are set in copies of its
scripts (`<sample>/reco_scripts`), and the sampling fractions are given to the noise of the ECAL barrel as an option.

## MVA calibration

The energy of the clusters is calibrated with a BDT (LightGBM), whose inputs are the energy of the cluster and the
fractions of energy in the layers, and whose target is the ratio of the energy of the particle to that of the
cluster. It is trained and evaluated with the scripts of `ALLEGRO/mva_cluster_calibrations` (see the README there),
on two reconstructed samples of the configuration, given in the section `mva`:

- `targets`: the steps to run, `train`, `evaluate` and/or `evaluate_reco`;
- `training_sample`: sample with a continuous energy spectrum, e.g. photons with `energy_range: [100, 105000]` and
  `theta_range: [40, 140]`, or a list of samples: in `config/chain.yaml`, `training` (photons and pi0s up to 105 GeV,
  shared with the photon ID) and `training_highE` (photons of 105-200 GeV, to calibrate up to 200 GeV), both with
  `energy_distribution: log`;
- `training_particles`: particles of the training samples used for the training (default: all), e.g. `[gamma]` for
  a sample of photons and pi0s (`train_calibration.py` takes as true energy that of the particle with the highest
  momentum, whatever its type);
- `evaluation_sample`: sample at fixed energies (`energies: [...]`), with one particle type and one angle (`clusters`
  in `config/chain.yaml`), on which `evaluate` applies the models in Python (`test_calibration.py`);
- `reco_evaluation_sample`: sample of the same kind reconstructed with `--calibrateClusters` (`clusters_smallSWcluster`
  in `config/chain.yaml`, i.e. the same events as `clusters`), on which `evaluate_reco`
  (`evaluate_calibration_reco.py`) uses the clusters calibrated in the reconstruction by `CalibrateCaloClusters`
  (`Calibrated<clusters>`). It evaluates the models used by that reconstruction: those trained here with
  `reco: data_from_workflow: [mva]`, otherwise those of FCCSW. In the first case, if `evaluate` also runs, its results
  are shown in the plots of `evaluate_reco`: on the same events the two agree;
- `clusters`: the cluster collections to calibrate, one model each (default `[EMBCaloClusters]`);
- `device` (`cpu` or `gpu`), `threads`, `mem_mb`: resources of the training;
- `extra_features`: use also theta and the position in the cell as inputs (`CalibrateCaloClusters` accepts both
  kinds of models, the extra features need k4RecCalorimeter v0.1.0pre19 or later);
- `suffix`, `label`: added to the names of the output files.

LightGBM and ONNX are not in the Key4hep stack: the scripts run with the Python of the virtual environment of
`mva_cluster_calibrations`, created once with `cd ALLEGRO/mva_cluster_calibrations && source setup.sh` (or of
`mva: python`).

| file | content |
|---|---|
| `mva/models/lgbm_calibration-<clusters>-energy-0-1000<suffix>.{onnx,txt}` | models (ONNX: for the reconstruction) |
| `mva/models/lgbm_calibration-<clusters>-energy-0-1000<suffix>.json` | how the model was made: inputs, samples (files, particles, energy and theta ranges, events), reconstruction (Key4hep stack, detector, options of the clustering), settings and results of the training, versions, git commit |
| `mva/plots/training-history-*.pdf`, `mva/plots/lgbm_importances-*.pdf` | history of the training, importance of the inputs |
| `mva/plots/e_resol_{raw,calib}_energy_<E>_*.pdf` | fits of the energy of the clusters at each energy, before and after the calibration |
| `mva/plots/{response,resolution}_vs_*.pdf`, `mva/plots/resolution_and_response_vs_energy_cal_*.pdf` | response and resolution vs energy |
| `mva/data/<label><suffix>_with_fitparams.json` | response and resolution at each energy, fit of the resolution vs energy |
| `mva/data/features-and-target-<clusters>.pkl` | inputs and target of the training |
| `mva/evaluation_reco/<label><suffix>_reco.json` | `evaluate_reco`: response and resolution at each energy before and after the calibration in the reconstruction, fit of the resolution vs energy |
| `mva/evaluation_reco/plots/e_resol_reco_energy_<E>_<clusters>.pdf`, `mva/evaluation_reco/plots/resolution_and_response_vs_energy_reco_<clusters>.pdf` | `evaluate_reco`: fits at each energy, response and resolution vs energy |
| `mva/logs/{train,evaluate,evaluate_reco}.log` | logs |

With `--calibrateClusters` (`reco_args`) the reconstruction reads `lgbm_calibration-CaloClusters.onnx`
(sliding-window clusters) and `lgbm_calibration-CaloTopoClusters.onnx` (topo clusters) from the data folder. These are
the models of FCCSW, downloaded by the workflow, unless `reco: data_from_workflow` includes `mva`: then they are links
to the models trained here, for the collections in `mva: clusters` (`EMBCaloClusters` and/or `EMBCaloTopoClusters`).
The training sample must not use them (`--calibrateClusters`).

## Photon ID

The clusters of the ECAL barrel are classified as photons or pi0s by a BDT (LightGBM), whose inputs are the energy and
the shower shape parameters of the cluster. It is trained with `ALLEGRO/pi0_photon_identification/bdt/train_BDT.py`
(see the README there) on a reconstructed sample of photons and pi0s, given in the section `photonid`:

- `targets`: the steps to run, `train` (train the models) and/or `evaluate` (measure their performance);
- `training_sample`: sample with photons and pi0s, e.g. `particles: [gamma, pi0]` with `energy_range: [100, 105000]`
  and `theta_range: [40, 140]` (`training` in `config/chain.yaml`, whose photons also train the MVA calibration); the
  leading cluster of each event is used;
- `evaluation_sample`: another sample of photons and pi0s, reconstructed with `--runPhotonID`
  (`photonid_evaluation` in `config/chain.yaml`), on which `evaluate`
  (`pi0_photon_identification/evaluate_pid.py`) reads the score computed in the reconstruction by `PhotonIDTool`
  (shape parameter `photonIDscore` of `PhotonID<input clusters>`, e.g. `PhotonIDCalibratedEMBCaloClusters`). It
  evaluates the models used by that reconstruction: those trained here with `reco: data_from_workflow: [photonid]`,
  otherwise those of FCCSW;
- `evaluation_methods`: the methods evaluated, `bdt` (default) and/or `trappist`. TRAPPIST is not trained by the
  workflow: its models are those of FCCSW, downloaded in the data folder. The evaluation sample must then also be
  reconstructed with `--reconstructPi0s true --runTRAPPIST` (as `photonid_evaluation` in `config/chain.yaml`).
  TRAPPIST is applied only to the clusters not paired into resolved pi0s by `PairCaloClustersPi0`, so its results are
  those of the chain pairing + TRAPPIST; the JSON file also gives the AUC of TRAPPIST alone (`aucNotPaired`). With both
  methods, the ROC curve of the BDT is drawn with that of TRAPPIST;
- `evaluation_energy_bins`: intervals of true energy of the evaluation (GeV, default `[0, 2, 5, 10, 20, 40, 60, 80,
  105]`); `working_points`: photon efficiencies of the working points (default `[0.8, 0.9, 0.95]`), i.e. the score
  thresholds giving them on the whole evaluation sample, for which the photon and pi0 efficiencies are given vs
  energy;
- `clusters`: the cluster collections, one model each (default `[EMBCaloClusters, EMBCaloTopoClusters]`, the names
  expected by the reconstruction);
- `energy_range`: range of the energy of the clusters (GeV, default `[0, 1000]`);
- `device` (`cpu` or `gpu`), `threads`, `mem_mb`: resources of the training; `split_seed`: seed of the split in
  training and test samples; `training_params`: JSON file with the parameters of the LightGBM training.

The script runs with the Python of the virtual environment of `pi0_photon_identification/bdt` (created with its
`setup.sh`) if it exists, otherwise with that of `mva_cluster_calibrations`, which has the same packages (or with
`photonid: python`).

| file | content |
|---|---|
| `photonid/models/bdt-photonid-weights-<clusters>.{onnx,txt}` | models (ONNX: for the reconstruction) |
| `photonid/models/bdt-photonid-settings-<clusters>.json` | settings read by the reconstruction (input variables, training parameters), and how the model was made (`trainingInfo`: input files, numbers of clusters, AUC and pi0 efficiency at fixed photon efficiency, versions, git commit) |
| `photonid/plots/bdt-photonid-*-<clusters>.pdf` | history of the training, importance of the inputs, BDT score, ROC curve, confusion matrices (on the test fraction of the training sample) |
| `photonid/evaluation/{bdt-photonid,trappist}-performance-<clusters>.json` | `evaluate`: AUC, ROC curve, working points (score thresholds, pi0 efficiencies), photon and pi0 efficiencies and AUC vs true energy, input files |
| `photonid/evaluation/plots/{bdt-photonid,trappist}-eval-*-<clusters>.pdf` | `evaluate`: score of photons and pi0s, ROC curve, efficiencies and AUC vs true energy |
| `photonid/logs/{train,evaluate}_<clusters>.log` | logs |

With `--runPhotonID` the reconstruction reads `bdt-photonid-{settings,weights}-EMBCalo{,Topo}Clusters.{json,onnx}` from
the data folder: those of FCCSW, downloaded by the workflow, or, with `reco: data_from_workflow` including `photonid`,
links to the models trained here. The training sample must not use them (`--runPhotonID`).

## Photon direction

The scripts of `ALLEGRO/direction` (see the README there) correct the S-curve of the theta and phi of the clusters of
the ECAL barrel and regress the direction of the photon without the origin constraint. They are run by the rules of
`rules/direction.smk`, configured in the section `direction` (example with the samples of the README:
`config/direction.yaml`):

- `targets`: the steps to run: `layer_fit` (parametrisation of the S-curve of each layer), `correction` and
  `correction_phi` (spline and NN corrections of the cluster theta and phi, with the plots of
  `plot_raw_spline_nn.py`), `mlp` and `transformer` (models of the
  direction), `origin_test` (the models on photons from the origin), `summary_plots`, and the studies (`studies` for
  all, or by name: `scurve_layers`, `scurve_decomposition`, `scurve_cells`, `position_windows`, `recentring`,
  `phi_layers`, `phi_resolution`, `pointing`, `attention`);
- `config`: `LArPb` or `LKrW`, in the names of the folders of the samples and of the outputs (the detector is that of
  the configuration);
- `sample_tag`: variant of the clusters in the names of the folders and of the outputs (default `recentered_theta`:
  position window re-centred in theta, constant `recentrePositionWindow` of `run_digi_reco_common.py`); `high_energy`:
  corrections trained on 0.1-200 GeV instead of 0.1-105 GeV; `run_tag`: tag of the NN corrections (default
  `<sample_tag>_layers[_0to200]`, as the final models of the README);
- `samples`: `{folder: sample or list of samples}`, the samples of the configuration read by the scripts from each
  folder `paper_<config>/<folder>` (the names of the README, e.g. `training_reconstruction_big_recentered_theta`,
  `clusters_for_angle_recentered_theta`, `clusters_for_angle_allcells`, `direction2_reconstruction`,
  `direction_vertex_reconstruction`; the folders needed by each step are listed in `rules/direction.smk`). The
  workflow makes these folders in `<outdir>/direction/samples`, with the file names of `runParallel.py`
  (`reconstruction_energy_<MeV>_thetaMinMax_<min>_<max>_particle_<particle>.root` for a point at fixed energy,
  `production_reconstruction_particle_<particle>.root` for an energy range): links to the reconstructed files, or
  their `hadd` when several points give the same file (e.g. `[training, training_highE]` for the 0.1-200 GeV
  training);
- `mlp`, `transformer`: the models of the direction, `{label: settings of the script}` (default: those of the summary
  plots of the README); the labels are those of the origin test and of the summary plots;
- `settings`: `{step: {setting: value}}`, other settings of the scripts (e.g. `transformer: {nEpochs: 5}`), given on
  their command line (`--set name=value`, see `setting()` in `direction/scurve_common.py`);
- `python`: Python of the virtual environment with PyTorch (default `direction/venv/bin/python`, made by
  `direction/setup.sh`); `threads`, `mem_mb`: resources of the jobs.

The samples are reconstructed with linear per-layer theta weights (`reco: constants: ecalBarrelThetaWeights: [-1, -1,
...]`), as in `config/direction.yaml`; the cells are saved (`--saveCells`) for the samples of the direction and the
evaluation sample of the clusters. The scripts run in `<outdir>/direction` and write their outputs there (`models/`,
`results/`, `plots/`, `data/`; logs in `logs/`); the NN trainings use the GPU if there is one (the transformer needs
one): their jobs have the resource `gpu=1`, so that `--resources gpu=1` runs them one at a time.

| file | content |
|---|---|
| `direction/results/layer_scurve_<config>[_<sample_tag>][_0to200].json` | `layer_fit`: parametrisation of the S-curve of each layer |
| `direction/models/correction_nn_<config>[_phi]_<run_tag>.{onnx,pt}`, `corrections_splines_*.json` | `correction(_phi)`: NN and spline corrections of the cluster theta (phi) |
| `direction/results/angular_resolution_<config>[_phi]_<run_tag>.json` | `correction(_phi)`: angular resolution vs energy (raw, spline, NN) |
| `direction/plots/allegro_style/comparison_raw_spline_nn_<config>[_phi]_<run_tag>_E_<emin>-<emax>_{residual,profile}.pdf` | `correction(_phi)`: residuals and mean residual vs nu of raw, spline and NN in the 11 GeV bins of 0-110 GeV (and 180-200 GeV with `high_energy`), ALLEGRO style (`plot_raw_spline_nn.py`; bins with less than 500 clusters skipped) |
| `direction/models/direction_{mlp,transformer}_<config>_*.pt`, `results/direction_{mlp,transformer}_*.txt` | `mlp`, `transformer`: models of the direction and their resolution |
| `direction/results/direction_origin_<config>.txt` | `origin_test`: resolution and bias of theta, phi, z0, d0 of the models on photons from the origin |
| `direction/plots/<config>/...` | plots of all the steps (`direction/summary_*.pdf`: `summary_plots`) |
| `direction/done/<study>` | written when a study has finished (its plots and tables are in `plots/` and `results/`) |

## Samples

A sample has a generator and a list of points; each point is split in jobs (chunks):

- `gun`: particle gun of ddsim, one point per particle, energy and theta (`energies`, `thetas`), or with energy and/or
  theta uniform in a range (`energy_range`, `theta_range`). With `energy_distribution: log` the momentum is uniform in
  log(p) (as many particles in each decade): ddsim cannot do it, so the particles are generated first as HepMC3 files
  by `utils/generate_particle_gun.py` (same angles as the gun of ddsim, from the origin), which ddsim reads;
- `pythia8`: events generated with Pythia8 with the command files of FCC-config, one point per process, e.g.
  `processes: [p8_ee_Zud_ecm91, p8_ee_ZH_ecm240]` (`FCCee/Generator/Pythia8/<process>.cmd`);
- `whizard`: events generated with Whizard (hadronised with Pythia6, as in the official FCC-ee samples) with the cards
  of FCC-config, one point per process, e.g. `processes: [wzp6_ee_mumuH_ecm240, wzp6_ee_eeH_ecm240]`
  (`FCCee/Generator/Whizard/<whizard_version>/<process>.sin`, default `v3.0.3`). Each job compiles and integrates the
  process (about one minute for simple processes) before generating its events, so jobs of a few events are
  inefficient; the cards writing LHEF files (for a separate parton shower) cannot be used;
- `displaced_photons`: events generated with `utils/generate_displaced_photons.py` (a different vertex in every event);
- `multiparticle_gun`: several particles per event (`utils/generate_multiparticle_gun.py`, the gun of the MLPF studies
  with the same configuration keys), one point per entry of `guns`;
- `hepmc_file`: events read from existing HepMC files.

The cards of the official FCC-ee productions, for Pythia8 and Whizard, are in the branch `winter2023` of FCC-config,
not in the FCC-config used for the reconstruction (that of the stack, or the local one). The Pythia8 cards of
`winter2023` also include the beam spot (vertex spread), unlike most of those of `main`. The card of each process is
then downloaded from GitHub at the branch, tag or commit `pythia8_ref` or `whizard_ref` (default `winter2023`; a
commit makes the production reproducible even if the branch changes) and saved in `<outdir>/<sample>/cards/`. The
download is done by Snakemake on the machine where it runs, also when the jobs run on HTCondor. With
`pythia8_ref: local` the Pythia8 command files of the FCC-config of `env.sh` (`$FCCCONFIG/Generator/Pythia8`) are
used instead, e.g. for `p8_ee_Zqq_ecm91`, which exists only in `main`. Other cards can be given with
`cards: {<process>: <file>}`.

The same physics can be generated with Pythia8 or with Whizard, by choosing the generator and the processes of the
sample, e.g. ZH at 240 GeV with `generator: pythia8` and `processes: [p8_ee_ZH_ecm240]`, or with `generator: whizard`
and `processes: [wzp6_ee_eeH_ecm240, wzp6_ee_mumuH_ecm240, ...]` (one card per Z decay).

The seed of the n-th job of a sample (n = 1, 2, ...) is `seed + n`. By default `seed` is different for each sample;
with `seed: 0` the jobs have the same seeds as `runParallel.py` with `initialSeed = 0`, and produce the same events.

The reconstruction (`reco: true`) uses the official ALLEGRO reconstruction of FCC-config (`run_digi_reco.py`), copied
for each sample so that its constants can be changed (`reco_constants`) without modifying FCC-config. The constants
of the calibration steps listed in `calibration: use` are set in the same way, and `reco_constants` overrides them.
With `reco: fccconfig: <FCC-config>/FCCee` the scripts are copied from another FCC-config than that of the stack (e.g.
a branch not yet merged).
A sample can reconstruct the simulation of another sample (`sim_from`), e.g. to reconstruct the same events with other
options.

## Correspondence with run_all_chain.sh and runParallel.py

| run_all_chain.sh | configuration |
|---|---|
| `doGDML` | `calibration: targets: [gdml]` |
| `doCalibrationFiles` | `xml` (always made for `sampling` and `upstream`; no update of k4geo and of the scripts) |
| `doX0plots` | `x0` |
| `doNeighbourMaps` | `neighbours`, or `reco: maps: true` |
| `doNoiseMaps` | `noise`, or `reco: maps: true` |
| `doSamplingFractions` (`runParallel.py --sampling`) | `sampling` |
| `doUpDownStreamCorrections` (`runParallel.py --upstream`) | `upstream` |
| `useUpdatedCalibrations = True` in `runParallel.py` | `calibration: use: [sampling, upstream]` |
| `doStudySFvsETheta` | `sampling_vs_energy`, `sampling_vs_theta` |
| `doClustersForPhotonIDTraining` | sample `training` of `config/chain.yaml` (photons and pi0s, shared by the MVA calibration and the photon ID) |
| `doProductionSim`, `doProductionReco` | sample `production` (photons, momentum uniform in log(p), theta 40-140 degrees; in `workflow/run_all_chain.sh`, not in `config/chain.yaml`) |
| `doClustersForMVATraining`, `doClustersForMVAEvaluation` | samples `training_highE` and `clusters` of `config/chain.yaml` |
| `doMVATraining` (LightGBM, `mva_cluster_calibrations`) | `mva: targets: [train]` |
| `test_calibration.py` in `mva_cluster_calibrations` | `mva: targets: [evaluate]` |
| `doMVAEvaluationReco` (`workflow/run_all_chain.sh` only; `evaluate_calibration_reco.py` in `mva_cluster_calibrations`) | `mva: targets: [evaluate_reco]`, on the sample `clusters_smallSWcluster` |
| `doPhotonIDTraining` (`workflow/run_all_chain.sh` only; `train_BDT.py` in `pi0_photon_identification/bdt`) | `photonid: targets: [train]`, on the sample `training` |
| `doPhotonIDEvaluation` (`workflow/run_all_chain.sh` only; `evaluate_pid.py` in `pi0_photon_identification`) | `photonid: targets: [evaluate]`, on the sample `photonid_evaluation` |
| `useTrainedModels` (`workflow/run_all_chain.sh` only) | `reco: data_from_workflow: [mva, photonid]` |

| runParallel.py | sample parameters |
|---|---|
| `--sim --energies E1 E2 --thetas T1 T2 --particles P` | `energies: [E1, E2]`, `thetas: [T1, T2]`, `particles: [P]` |
| `--sim --thetaMinMax TMIN TMAX` | `theta_range: [TMIN, TMAX]` |
| `--reco --simInput DIR` | `reco: true` (and `sim_from: <sample>` to reuse the simulation of another sample) |
| `--clusters` | `reco: true` |
| `--simprod` | `energy_range: [100, 105000]`, `energy_distribution: log`, `drop_hits: [...]` (see `config/chain.yaml`) |
| `--simprod --energyMinMax EMIN EMAX` | `energy_range: [EMIN, EMAX]` |
| `--simprod --no-logEnergy` | `energy_distribution: uniform` (default of the workflow) |
| `--simprod --hepmcGun=OPTIONS` | `generator: displaced_photons`, `generator_args: "OPTIONS"` |
| `--recprod` | `reco: true` |
| `-j N` | `threads: N` |
| `--nEvt N` | `events: N` |
| `--addNoise`, `--calibrateClusters`, ... | `reco_args: "--addNoise ..."` |
| `--SF`, `--corrections` (with `useUpdatedCalibrations`) | `calibration: use: [sampling, upstream]`, or `reco_constants: {ecalBarrelSamplingFraction: [...], ...}` |

## Notes

- Snakemake reruns a job when its output is missing or older than its inputs, or when its command or parameters
  change. The outputs of the single jobs are temporary, so changing e.g. the seed of a sample does not reprocess the
  points already merged: remove the merged files, or use `--forcerun <rule>` / `--forceall`.
- `hadd` of the ROOT 6.40 nightlies crashes at exit (double free in a global destructor) after writing the complete
  output: the merge rule only reports its exit code in the log, and checks the number of events of the output instead.
  This also happens with `runParallel.py`, which ignores the exit code of `hadd`.
- `config/test_chain.yaml`, given after `config/chain.yaml`, is a small version of the full chain (calibrations with
  `use: [sampling, upstream]`, maps, X0 plots, samples, MVA training and evaluation, about 200 jobs), to test all
  its steps, e.g. on a new machine or on HTCondor.
- To compare the samples with those of another machine (e.g. lxplus), run with the same software stack and without
  local packages: e.g. a directory with only a link to `env.sh`, given with `--config basedir=<directory>`. With
  more threads per simulation job (`threads`), ddsim writes the events in the order in which they are completed,
  which can differ between runs.
- `config/test.yaml` is a small test with all the generators. Its samples with `seed: 0` were checked to produce
  exactly the same events as `runParallel.py` (`--sim`, `--reco`, `--simprod`, `--recprod`, `--simprod --hepmcGun`),
  for all the collections of the simulation and of the reconstruction. Both now use the steering file of FCC-config
  (`sim_steering` here, `--simSteering` in `runParallel.py`), with the same settings on top of it.
- The geometry is read from `$K4GEO` inside the jobs, so Snakemake does not see its changes: after a change of the
  geometry, run again the steps that depend on it with `--forcerun <rule>` (e.g. `gdml`, `calibration_xml`,
  `neighbour_map`, `ecal_barrel_noise`, `ecal_endcap_noise`, `noise_map`, `material_scan`), or remove their outputs.
- The number of layers of the ECAL barrel is written in several scripts of ALLEGRO and FCC-config. When it changes,
  run `sampling_fractions/write_calibration_xml.py` by hand (without `--no-update`), as before. `geometry/material_scan.py`
  and the legacy scripts also assume `ALLEGRO_o1_v03`.
- The calibration chain was compared with `runParallel.py` and `run_all_chain.sh`: the neighbour maps, the
  capacitances and the noise maps are identical, and with `seed: 0` the sampling fractions are identical to those of
  `runParallel.py --sampling` run with the same software.

## Next steps

- running on HTCondor was tested on lxplus with `config/test.yaml` (the samples are identical to those produced on
  the local machine with the same software, see above) and with `config/test_chain.yaml` (all the steps of the chain,
  including the MVA calibration); still to be tried there: large productions, and the MVA training on GPU nodes.
