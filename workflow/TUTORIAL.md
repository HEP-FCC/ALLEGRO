# Tutorial: ALLEGRO samples and calibrations with the Snakemake workflow

This tutorial goes step by step from a first test to productions on HTCondor. The reference for all the options is
[README.md](README.md); the parameters of a sample are described at the top of
[config/chain.yaml](config/chain.yaml), and all the defaults are in [config/config.yaml](config/config.yaml).

Contents:

1. [What the workflow does](#1-what-the-workflow-does)
2. [Setup](#2-setup)
3. [A first run](#3-a-first-run)
4. [Your own samples](#4-your-own-samples)
5. [Working with Snakemake](#5-working-with-snakemake)
6. [The calibration chain](#6-the-calibration-chain)
7. [MVA calibration and photon ID](#7-mva-calibration-and-photon-id)
8. [run_all_chain.sh](#8-run_all_chainsh)
9. [Running on lxplus with HTCondor](#9-running-on-lxplus-with-htcondor)
10. [Reproducibility](#10-reproducibility)
11. [Troubleshooting](#11-troubleshooting)

## 1. What the workflow does

You describe in a YAML file **what** you want (samples, calibration steps, trainings); Snakemake works out **how**:
which jobs are needed, in which order, and which outputs already exist and are up to date. For one sample the chain
is

```
generation (Pythia8, Whizard, ...; not for the particle gun)
  -> simulation (ddsim, one job per chunk of events) -> merge
  -> reconstruction (run_digi_reco.py of FCC-config, on blocks of events) -> merge
```

and before it, when needed, the calibration chain (sampling fractions, upstream/downstream corrections, neighbour
and noise maps, ...) and the training of the ML models of the clusters (MVA calibration, photon ID). Each step is a
*rule* (in `rules/*.smk`); a rule runs one job per output file (e.g. one simulation job per chunk).

Three things to keep in mind:

- **only what is missing or outdated is produced**: running the same command again does nothing if everything is
  there, and after a failure it continues where it stopped;
- **nothing is modified in k4geo, FCC-config or ALLEGRO**: modified xml files and reconstruction scripts are written
  in the output directory;
- **the software of the jobs is the one of your work area**: every job runs `source env.sh` there, exactly as you do
  by hand.

## 2. Setup

### The work area

The workflow expects a work area with `env.sh` (the script that sets up the Key4hep stack and the local packages)
and the ALLEGRO repository inside it:

```
<work area>/
  env.sh            # e.g. from FCC-scripts, or a simple one, see below
  ALLEGRO/          # this repository
  k4geo/, ...       # optional: local packages set up by env.sh
  run/              # e.g. where you run the workflow and the outputs go
```

`env.sh` must set up the stack (it must set `KEY4HEP_STACK`). Without local packages, a minimal `env.sh` is

```bash
source /cvmfs/sw-nightlies.hsf.org/key4hep/setup.sh "$@"
```

One can also setup the directory with
```bash
git clone ssh://git@gitlab.cern.ch:7999/gmarchio/FCC-scripts.git
<uncomment packages that you want to download locally in FCC-scripts/packages.txt>
source FCC-scripts/bootstrap.sh
```

The work area can also be another directory, given with `--config basedir=<directory>` (see
[Reproducibility](#10-reproducibility)).

### Snakemake

Once per clone of ALLEGRO:

```bash
cd ALLEGRO/workflow
./setup.sh
```

This creates `.venv` with Snakemake and its HTCondor plugin, with a Python of cvmfs independent of the Key4hep stack.
You never need to activate it: `run.sh` uses it. It does not matter whether you start `run.sh` from a fresh shell or
from a shell with the stack set up.

### Python for the ML steps (only for section 7)

LightGBM and ONNX are not in the Key4hep stack. For the training and the evaluation of the MVA calibration and of the
photon ID, create once the virtual environment of `mva_cluster_calibrations` (also used for the photon ID):

```bash
cd ALLEGRO/mva_cluster_calibrations
source setup.sh
```

## 3. A first run

From the directory where the outputs should go:

```bash
mkdir -p run && cd run
W=../ALLEGRO/workflow
```

### Dry run

```bash
$W/run.sh -n --configfile $W/config/test.yaml --config outdir=test_workflow
```

`-n` shows the jobs that would be run, without running them. At the end you see a summary like

```
Job stats:
job                  count
-------------------  -------
generate                 ...
simulate                 ...
reconstruct              ...
...
total                    ...
```

Add `-p` to also see the command of each job. Always start with a dry run: it checks the configuration, and shows
whether the workflow would do what you expect.

### Run

```bash
$W/run.sh --configfile $W/config/test.yaml --config outdir=test_workflow
```

`config/test.yaml` is a small test with all the generators (particle gun, Pythia8, Whizard, displaced photons), which
takes a few minutes on a machine with many cores. By default all the cores of the machine are used (limit them with
e.g. `--cores 16`), and the memory of the jobs is kept below 90% of that of the machine.

### The outputs

```
test_workflow/
  clusters/                       # one directory per sample
    sim/gamma_E10000_th90.root      # simulation, one file per point
    reco/gamma_E10000_th90.root     # reconstruction
    reco_scripts/                   # the reconstruction scripts used for this sample
    logs/{gen,sim,reco}/<point>/chunk<n>.log
    benchmarks/                     # time and memory of each job
  zqq/ ...
  data/                           # neighbour and noise maps (made by the workflow, reco: maps: true)
```

A *point* is one particle, energy and angle of a gun sample (`gamma_E10000_th90`: photons of 10000 MeV at 90
degrees; with ranges, e.g. `pi0_E100-105000_th90`), or one process of a generator sample (`p8_ee_Zud_ecm91`).
The outputs of the single jobs are deleted once merged.

### Run it again

```bash
$W/run.sh --configfile $W/config/test.yaml --config outdir=test_workflow
```

Nothing happens (`Nothing to be done`). Now remove one output and run again:

```bash
rm test_workflow/clusters/reco/gamma_E10000_th90.root
$W/run.sh -n --configfile $W/config/test.yaml --config outdir=test_workflow
```

Only the reconstruction of that point is redone, not the simulation.

## 4. Your own samples

Write your samples in a file, e.g. `my_samples.yaml`:

```yaml
outdir: my_production
reco:
  data_folder: data
  maps: true            # make the neighbour and noise maps in my_production/data if they are missing

samples:
  # photons at fixed energies (MeV) and angles (degrees): one point per particle, energy and angle
  photons:
    particles: [gamma]
    energies: [1000, 10000, 50000]
    thetas: [90, 60]
    events: 1000
    reco: true

  # photons and pi0s with energy and theta uniform in a range, without the hits of the tracker
  showers:
    particles: [gamma, pi0]
    energy_range: [100, 105000]
    theta_range: [40, 140]
    events: 20000
    drop_hits: [VertexBarrel, VertexEndcap, DCH_v2, SiWrB, SiWrD]
    reco: true
    reco_args: "--calibrateClusters --runPhotonID"

  # the same simulated events, reconstructed with other options
  showers_noise:
    sim_from: showers
    reco: true
    reco_args: "--addNoise"

  # Z -> qq with Pythia8 (cards of the branch winter2023 of FCC-config, downloaded from GitHub)
  zqq:
    generator: pythia8
    processes: [p8_ee_Zud_ecm91]
    events: 10000
    events_per_job: 1000
    threads: 8
    reco: true

  # ZH, H -> anything, Z -> mumu with Whizard
  zh:
    generator: whizard
    processes: [wzp6_ee_mumuH_ecm240]
    events: 2000
    events_per_job: 200
    reco: true
```

and run it:

```bash
$W/run.sh -n --configfile my_samples.yaml      # check
$W/run.sh --configfile my_samples.yaml         # run
```

The most used parameters of a sample (all of them are described at the top of `config/chain.yaml`):

| parameter | meaning |
|---|---|
| `generator` | `gun` (default), `pythia8`, `whizard`, `displaced_photons`, `multiparticle_gun`, `hepmc_file` |
| `particles`, `energies`, `energy_range`, `thetas`, `theta_range` | particle gun (energies in MeV, angles in degrees) |
| `energy_distribution` | with `energy_range`: `uniform` (default) or `log` (uniform in log(p), as many particles per decade) |
| `processes` | Pythia8 or Whizard processes (names of the cards of FCC-config) |
| `events` | number of events **per point** |
| `events_per_job`, `threads` | size and threads of the simulation jobs |
| `reco`, `reco_args` | run the reconstruction, with extra options of `run_digi_reco.py` |
| `reco_constants` | constants of the reconstruction to change, e.g. `{ecalBarrelSamplingFraction: [...]}` |
| `sim_from` | reconstruct the simulation of another sample |
| `drop_hits` | detectors whose hits are not saved |
| `sim_steering`, `detailed_shower_mode`, `crossing_angle_boost` | steering file of ddsim (default: that of FCC-config for the detector, `$FCCCONFIG/FullSim/ALLEGRO/ALLEGRO_<version>/SteeringFile_ALLEGRO_<version>.py`), detailed shower mode (default `false`) and crossing angle boost (default: none for the particle guns) |
| `seed` | seed of the first job (different by default for each sample; `0`: as `runParallel.py`) |
| `merge_sim`, `merge_reco`, `keep_chunks` | keep the files of the single jobs, e.g. for large samples (see README) |

Each sample has its own seeds, so two samples with the same parameters but different names are statistically
independent.

To change a value without editing the file, use `--config`, e.g. `--config outdir=test2`. A second configuration
file overrides the values of the first one, also inside `samples:`: this is how `config/test_chain.yaml` makes a small
version of `config/chain.yaml`, and how the site files (`config/site_*.yaml`) set the options of a machine.

## 5. Working with Snakemake

All the options are passed by `run.sh` to Snakemake:

| command | what it does |
|---|---|
| `run.sh -n ...` | dry run: list the jobs |
| `run.sh -n -p ...` | ... with their commands |
| `run.sh <file> --configfile ...` | produce only `<file>` and what it needs, e.g. `my_production/photons/reco/gamma_E1000_th90.root` (the files come first: `--configfile` and `--config` would read them as their values) |
| `run.sh ... --cores 16` | use at most 16 cores |
| `run.sh ... --forcerun reconstruct` | run again all the jobs of a rule (and what depends on them) |
| `run.sh ... --list-changes params` | outputs whose parameters changed since they were made |
| `run.sh ... --dag \| dot -Tpdf > dag.pdf` | draw the graph of the jobs |
| `run.sh ... --unlock` | remove the lock left by a Snakemake that was killed |
| `status.sh [-r] [log]` | status of a run, also while it is running: jobs of each rule done, running, waiting and failed, the failed ones with their log (`-r`: also the running ones). Run it from the directory of the workflow; by default it reads the last log in `.snakemake/log/` |

Good to know:

- a job is run again if its output is missing, older than its inputs, or if its command or parameters changed. If
  you change e.g. the `reco_args` of a sample, its reconstruction is redone, not its simulation;
- the jobs of the other steps continue when one fails (`--keep-going`); the failed ones are listed at the end, with
  their log. Fix the problem and run the same command again;
- the log of each job is in `<outdir>/<sample>/logs/...` (or `<outdir>/<step>/logs/` for the calibration and the
  models); the log of Snakemake itself is in `.snakemake/log/` of the directory where you run it;
- Snakemake does not see changes of the geometry in k4geo or of the software stack: after such a change, run again the
  steps concerned with `--forcerun <rule>`, or remove their outputs.

## 6. The calibration chain

The calibration steps are requested in the section `calibration`:

```yaml
calibration:
  targets: [neighbours, noise, sampling, upstream]
  use: [sampling, upstream]
```

- `targets`: the steps to run (`gdml`, `xml`, `x0`, `neighbours`, `noise`, `sampling`, `upstream`,
  `sampling_vs_energy`, `sampling_vs_theta`);
- `use`: pass the results of these steps to the following ones: the sampling fractions to the upstream corrections,
  to the noise of the ECAL barrel and to the reconstruction, the upstream/downstream corrections to the
  reconstruction. Without `use`, the constants written in the scripts of FCC-config are used.

With `use: [sampling, upstream]`, the reconstruction of your samples waits for the calibrations, and is redone if
they change. To run only the calibrations, without samples:

```bash
$W/run.sh --config outdir=my_calibration 'calibration={targets: [neighbours, noise, sampling, upstream]}'
```

The results are in `<outdir>/sampling/SF.json`, `<outdir>/upstream/corr_params_1d.json` (with their plots),
`<outdir>/data` (maps), `<outdir>/geometry` (GDML, xml files, X0 plots). The samples of the calibrations (particles,
energies, events) can be changed in the subsections `calibration: sampling:`, `calibration: upstream:`, ... (see
`config/config.yaml`).

## 7. MVA calibration and photon ID

The energy of the clusters is calibrated with a BDT (section `mva`), and the clusters are classified as photons or
pi0s by another BDT (section `photonid`). Both are trained on reconstructed samples of the configuration, and can be
evaluated:

```yaml
mva:
  targets: [train, evaluate, evaluate_reco]
  training_sample: [training, training_highE]     # continuous energy spectrum, up to 105 GeV and 105-200 GeV
  training_particles: [gamma]                     # only the photons (training also has the pi0s of the photon ID)
  evaluation_sample: clusters                     # photons at fixed energies: model applied in Python
  reco_evaluation_sample: clusters_smallSWcluster # same events, reconstructed with --calibrateClusters
  clusters: [EMBCaloClusters, EMBCaloTopoClusters]
  device: cpu                                     # or gpu

photonid:
  targets: [train, evaluate]
  training_sample: training                       # photons and pi0s (the same sample as the calibration)
  evaluation_sample: photonid_evaluation          # other photons and pi0s, reconstructed with --runPhotonID

reco:
  data_from_workflow: [mva, photonid]             # the reconstruction uses the models trained here
```

The samples are those of `config/chain.yaml`. With `reco: data_from_workflow`, the data folder of the reconstruction
contains links to the models trained by the workflow instead of those of FCCSW: the samples reconstructed with
`--calibrateClusters` or `--runPhotonID` wait for the training, and are reconstructed again when the models change.
The evaluations then measure the performance of these models **as applied in the reconstruction**:

- `mva: evaluate_reco`: response and resolution vs energy of the clusters calibrated by `CalibrateCaloClusters`; on
  the same events, it must agree with `evaluate` (the model applied in Python), shown in the same plots;
- `photonid: evaluate`: AUC, ROC curve, pi0 efficiency at 80/90/95% photon efficiency, efficiencies vs energy, with
  the score computed by `PhotonIDTool`, on a sample independent of the training.

Without `data_from_workflow`, the same evaluations measure the models of FCCSW used by the reconstruction.

The outputs are in `<outdir>/mva/{models,plots,data,evaluation_reco}` and `<outdir>/photonid/{models,plots,evaluation}`.
A complete small example of the whole chain, with training and evaluations, is

```bash
$W/run.sh --configfile $W/config/chain.yaml $W/config/test_chain.yaml --config outdir=test_chain
```

(about 250 jobs, a bit more than one hour on a machine with many cores, or on HTCondor; the numbers of events are
too small for meaningful results, it only tests that all the steps work).

## 8. run_all_chain.sh

If you used `utils/run_all_chain.sh`, `workflow/run_all_chain.sh` does the same with the workflow: set the flags at
the top of the script (`doSamplingFractions=1`, `doMVATraining=1`, `doPhotonIDEvaluation=1`, ...) and run it from
`run/`:

```bash
../ALLEGRO/workflow/run_all_chain.sh -n      # dry run
../ALLEGRO/workflow/run_all_chain.sh         # run (add --htcondor on lxplus)
```

It writes the configuration of the workflow in `<runname>/log/workflow_config.yaml` (a good starting point for your
own configuration) and runs all the selected steps at once. The differences with the old script are listed in its
header, and the correspondence of the flags and of the options of `runParallel.py` with the configuration is in the
README.

## 9. Running on lxplus with HTCondor

With `--htcondor` the jobs are submitted to HTCondor, while Snakemake itself keeps running on the machine where you
start it, submitting the jobs when their inputs are ready. Step by step:

1. **Work area on AFS, outputs on EOS.** The batch nodes must see the work area (with `env.sh`, ALLEGRO and its
   `.venv`) and the outputs: put the work area in `/afs/cern.ch/work/...` and the outputs in `/eos/user/...`. Run
   `./setup.sh` in `ALLEGRO/workflow` there too.

2. **Site settings.** Copy `config/site_lxplus.yaml` (4 threads per simulation job, MVA on CPU) and set the output
   directory, e.g.

   ```yaml
   outdir: /eos/user/<initial>/<user>/allegro/my_production
   ```

3. **A session that survives the logout.** Snakemake must run until the end. Log in to a fixed node (a `tmux`
   session lives on one node, while `lxplus.cern.ch` sends you to a different node each time), and start `tmux`
   with a Kerberos token that is renewed:

   ```bash
   ssh lxplus.cern.ch hostname          # e.g. lxplus935.cern.ch
   ssh lxplus935.cern.ch
   k5reauth -f -- tmux new -s workflow
   ```

   Later: `ssh lxplus935.cern.ch` then `tmux attach -t workflow`.

4. **Run**, inside tmux, from the work area:

   ```bash
   cd run
   W=../ALLEGRO/workflow
   $W/run.sh -n --htcondor --configfile my_samples.yaml site_lxplus.yaml
   $W/run.sh --htcondor --configfile my_samples.yaml site_lxplus.yaml > workflow.log 2>&1
   ```

5. **Follow it**: `$W/status.sh` (jobs of each rule done, running, waiting and failed, and the summary of
   `condor_q`), `tail -f workflow.log` (the progress is in the lines `n of N steps done`), `condor_q` for the
   jobs in the queue. The stdout/stderr of the HTCondor jobs are in `.snakemake/htcondor/<rule>/`, the logs of the
   commands in the `logs` directories of the outputs, as in local runs.

Notes:

- the light jobs (downloads of the cards, links, fits of the calibrations) run on the lxplus node itself;
- a job that fails is submitted again up to twice: on EOS, jobs starting together on different nodes sometimes fail
  to create the same new directory (`Failed to create output directory ... No such file or directory`), and the
  retry fixes it;
- the maximum running time of the jobs is that of the `workday` flavour (8 hours); for longer jobs, e.g.
  `--set-resources "simulate:classad_JobFlavour='tomorrow'"`;
- if Snakemake stops (e.g. the session is lost), run the same command again: it resumes, keeping what is done;
- Snakemake writes a cache in `~/.cache/snakemake`: if your AFS home is full (`fs lq ~`), Snakemake fails with
  `Disk quota exceeded`; move `~/.cache` to your work volume and leave a link:
  `cp -a ~/.cache /afs/cern.ch/work/<i>/<user>/.cache && rm -rf ~/.cache && ln -s /afs/cern.ch/work/<i>/<user>/.cache ~/.cache`.

## 10. Reproducibility

- **The software.** The nightlies change every day, also during a long run: pin the version of the stack with
  `--config 'env_args=--lcg -r Mon'` (options of the Key4hep setup script, passed by `env.sh`), or use a release.
- **Local packages.** A work area with modified packages (e.g. k4geo, k4RecCalorimeter) gives other results than the
  stack: to produce samples with the stack only, use a directory containing only a link to `env.sh`, given with
  `--config basedir=<directory>`.
- **Seeds.** The seed of the n-th job of a sample is `seed + n`; with the same configuration and software, the same
  events are produced (with several threads per simulation job, ddsim writes the events in the order in which they
  are completed, which can change between runs).
- **Keep the configuration** of each production: the files you passed with `--configfile` and the command line. The
  reconstruction scripts used are in `<outdir>/<sample>/reco_scripts`, the models of the ML steps contain how they
  were made (JSON files next to them).

## 11. Troubleshooting

| symptom | cause and fix |
|---|---|
| `Directory cannot be locked` | another Snakemake runs in the same directory, or one was killed: if none is running, `run.sh --unlock ...` |
| a job failed | read its log (path printed by Snakemake), fix, run the same command again |
| `MissingInputException` / `is not one of the samples` | a step needs a sample not in the configuration (e.g. `mva: training_sample`): add it or fix its name |
| `must be reconstructed with ... (reco_args: --runPhotonID)` | the evaluation sample of the photon ID (or of the MVA calibration) must be reconstructed with that option |
| `ERROR: the setup of the software stack with env.sh failed` | `env.sh` not found in `basedir`, or it fails: try `source env.sh` by hand in a fresh shell |
| `.../venv/bin/python not found` | create the Python environment of section 2 (ML steps) |
| `Disk quota exceeded` on lxplus | AFS home full, see section 9 |
| the outputs are not redone after a change of k4geo or of the stack | Snakemake does not see it: `--forcerun <rule>` or remove the outputs |
