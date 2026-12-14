#!/usr/bin/bash

# run_all_chain.sh
# the steps of utils/run_all_chain.sh, run with the Snakemake workflow instead of runParallel.py
#
# usage, from the directory where the outputs should go (e.g. run/):
#   ../ALLEGRO/workflow/run_all_chain.sh [snakemake options]
# e.g. -n for a dry run (the list of the jobs is printed at the end), --cores 32, --forcerun noise_map, or
# --htcondor to submit the jobs to HTCondor (see run.sh and README.md)
#
# The steps are selected with the same flags as in utils/run_all_chain.sh. The script writes a configuration file
# of the workflow, $runname/log/workflow_config.yaml, with the calibration steps and the samples of the selected
# steps, and runs the workflow once for all of them: Snakemake runs the jobs of all the steps at the same time, in
# the order required by their dependencies, and skips the outputs that are already there and up to date. Steps
# already done can therefore stay selected; to redo one, remove its outputs or use --forcerun <rule>.
#
# Differences with utils/run_all_chain.sh:
# - the outputs are those of the workflow (see README.md), e.g. $runname/sampling/SF.json,
#   $runname/upstream/corr_params_1d.json, $runname/geometry/plots, $runname/data, $runname/<sample>/{sim,reco};
#   the simulation and the reconstruction of a sample are in the same directory (e.g. production/sim and
#   production/reco instead of production_simulation and production_reconstruction);
# - the calibration xml files are written in $runname/geometry/xml, and k4geo, ALLEGRO and FCC-config are never
#   modified;
# - with useUpdatedCalibrations=1 (as useUpdatedCalibrations = True in runParallel.py) the sampling fractions are
#   also used for the noise of the ECAL barrel, besides the upstream corrections and the reconstruction;
# - with makeMaps=1 the reconstruction makes the neighbour and noise maps in $runname/data if they are missing,
#   also when doNeighbourMaps and doNoiseMaps are 0;
# - doStudySFvsETheta writes the plots in $runname/sampling_vs_{energy,theta}/plots;
# - doMVATraining trains the MVA calibration with the scripts of ALLEGRO/mva_cluster_calibrations (LightGBM, not
#   XGBoost) on the photons of doClustersForMVATraining, and doMVAEvaluation evaluates it on the photons of
#   doClustersForMVAEvaluation: models, plots and results in $runname/mva/{models,plots,data}. The samples are
#   produced if needed, also if doClustersForMVATraining and doClustersForMVAEvaluation are 0;
# - doPhotonIDTraining (not in utils/run_all_chain.sh) trains the photon ID BDT with
#   ALLEGRO/pi0_photon_identification/bdt/train_BDT.py on the photons and pi0s of doClustersForPhotonIDTraining: models
#   and plots in
#   $runname/photonid/{models,plots}; the sample is produced and reconstructed if needed;
# - doMVAEvaluationReco (not in utils/run_all_chain.sh) evaluates the MVA calibration applied in the reconstruction of
#   doClustersWithCalibrations (response and resolution vs energy): results in $runname/mva/evaluation_reco;
# - doPhotonIDEvaluation (not in utils/run_all_chain.sh) evaluates the photon ID (BDT and TRAPPIST, with the models of
#   FCCSW for TRAPPIST) on an independent sample of photons and pi0s (photonid_evaluation), reconstructed with the MVA
#   calibration, the photon ID and TRAPPIST: results in $runname/photonid/evaluation;
# - with useTrainedModels=1 the reconstruction of doClustersWithCalibrations uses the MVA calibration and the photon
#   ID trained here (doMVATraining, doPhotonIDTraining) instead of those of FCCSW (reco: data_from_workflow), also
#   in the sample of doPhotonIDEvaluation.

# runname="paper_LArPb"
runname="test"
# compact file of the detector, relative to $K4GEO
xmldir=FCCee/ALLEGRO/compact/ALLEGRO_o1_v03
xmlfileFullDet=ALLEGRO_o1_v03
# base name of xml file for ECal barrel - should be the same in ALLEGRO_o1_v03.xml
xmlfileECal=ECalBarrel_thetamodulemerged

# number of threads of each ddsim job
nThreads=8
# merge the calorimeter hit contributions of the same MCParticle in the simulation (much smaller files; 0 e.g. for the
# event displays of the shower hits)
mergeCaloContributions=1

# create GDML for event display
doGDML=0
# create xml files needed for sampling and upstream/downstream correction studies
doCalibrationFiles=0
# create plots of X/XO
doX0plots=0
# create maps of cell neighbours for topoclustering
doNeighbourMaps=0
# calculate sampling fractions
doSamplingFractions=0
# study SF vs E, theta
doStudySFvsETheta=0
# create map of cell noise for topoclustering and noise tools
doNoiseMaps=1
# calculate up/downstream corrections
doUpDownStreamCorrections=0
# production of photons and pi0s, momentum uniform in log(p), theta 40-140 degrees, for the training of the MVA energy
# calibration (photons) and of the photon ID
doClustersForPhotonIDTraining=0
# produce photon samples for training the MVA energy calibration above 105 GeV (up to 200 GeV); below, the photons of
# the sample for the photon ID training (doClustersForPhotonIDTraining) are used
doClustersForMVATraining=0
# train the energy MVA calibration (LightGBM, with ALLEGRO/mva_cluster_calibrations; device: cpu or gpu)
doMVATraining=0
mvaDevice=cpu
# produce photon samples for testing the MVA energy calibration
doClustersForMVAEvaluation=0
# evaluate the energy MVA calibration (response and resolution vs energy)
doMVAEvaluation=0
# evaluate the energy MVA calibration applied in the reconstruction of doClustersWithCalibrations
doMVAEvaluationReco=0
# produce clusters adding also output of MVA calibration and photonID tool
doClustersWithCalibrations=0
# train the photon ID BDT (LightGBM, with ALLEGRO/pi0_photon_identification/bdt; device: cpu or gpu) on the photons
# and pi0s of doClustersForPhotonIDTraining
doPhotonIDTraining=0
photonIDDevice=cpu
# evaluate the photon ID (score computed in the reconstruction) on an independent sample of photons and pi0s
doPhotonIDEvaluation=0
# use the MVA calibration and the photon ID trained here (doMVATraining, doPhotonIDTraining) in the reconstruction of
# doClustersWithCalibrations and doPhotonIDEvaluation, instead of the models of FCCSW
useTrainedModels=0

doSimulation=0
doReconstruction=0
doProductionSim=0
doProductionReco=0

# use the sampling fractions and the upstream/downstream corrections computed here in the following steps
# (as useUpdatedCalibrations in runParallel.py)
useUpdatedCalibrations=0
# make the neighbour and noise maps in $runname/data if the reconstruction needs them and they are missing
makeMaps=1

# keep the outputs of the single jobs after merging them: false, true, or a list of steps, e.g. [sim, reco]
keepChunks=false

workflowdir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p $runname/log

exec_cmd() {
    local cmd="$1"
    local log="$2"
    echo
    echo "Executing command $cmd"
    echo "Output will be recorded in file $log"
    echo
    eval "$cmd" >"$log" 2>&1
    retcode=$?
    if [ $retcode -eq 0 ]; then
	echo -e "\e[1;42mDONE\e[0m"
	echo
    else
	echo -e "\e[1;41mFAILED\e[0m (see $log)"
	exit $retcode
    fi
}

yesno() { (( $1 > 0 )) && echo true || echo false; }

# Calibration steps
targets=()
(( doGDML > 0 )) && targets+=(gdml)
(( doCalibrationFiles > 0 )) && targets+=(xml)
(( doX0plots > 0 )) && targets+=(x0)
(( doNeighbourMaps > 0 )) && targets+=(neighbours)
(( doSamplingFractions > 0 )) && targets+=(sampling)
(( doStudySFvsETheta > 0 )) && targets+=(sampling_vs_energy sampling_vs_theta)
(( doNoiseMaps > 0 )) && targets+=(noise)
(( doUpDownStreamCorrections > 0 )) && targets+=(upstream)
use=()
(( useUpdatedCalibrations > 0 )) && use=(sampling upstream)
mvatargets=()
(( doMVATraining > 0 )) && mvatargets+=(train)
(( doMVAEvaluation > 0 )) && mvatargets+=(evaluate)
(( doMVAEvaluationReco > 0 )) && mvatargets+=(evaluate_reco)
photonidtargets=()
(( doPhotonIDTraining > 0 )) && photonidtargets+=(train)
(( doPhotonIDEvaluation > 0 )) && photonidtargets+=(evaluate)
datafromworkflow=()
(( useTrainedModels > 0 && doMVATraining > 0 )) && datafromworkflow+=(mva)
(( useTrainedModels > 0 && doPhotonIDTraining > 0 )) && datafromworkflow+=(photonid)

config=$runname/log/workflow_config.yaml
cat > $config <<EOF
# written by $(realpath "$0") on $(date)
outdir: $runname
detector: $xmldir/$xmlfileFullDet.xml
keep_chunks: $keepChunks
merge_calo_contributions: $(yesno $mergeCaloContributions)
reco:
  data_folder: data
  maps: $(yesno $makeMaps)
  data_from_workflow: [$(IFS=,; echo "${datafromworkflow[*]}")]
calibration:
  targets: [$(IFS=,; echo "${targets[*]}")]
  use: [$(IFS=,; echo "${use[*]}")]
  ecal_barrel_xml: $xmlfileECal
  # e-, 20 GeV, flat theta spectrum (30-150 degrees), 10000 events: see config/config.yaml
  sampling:
    threads: $nThreads
  # e-, 10-100 GeV at 90 degrees, and 50-90 degrees at 10 GeV, 2000 events per point: see config/config.yaml
  sampling_vs_energy:
    threads: $nThreads
  sampling_vs_theta:
    threads: $nThreads
  # e-, 1-100 GeV, theta 85-95 degrees, 5000 events per energy: see config/config.yaml
  upstream:
    threads: $nThreads
mva:
  targets: [$(IFS=,; echo "${mvatargets[*]}")]
  training_sample: [training, training_highE]
  training_particles: [gamma]
  evaluation_sample: clusters
  reco_evaluation_sample: clusters_smallSWcluster
  device: $mvaDevice
photonid:
  targets: [$(IFS=,; echo "${photonidtargets[*]}")]
  training_sample: training
  evaluation_sample: photonid_evaluation
  evaluation_methods: [bdt, trappist]
  device: $photonIDDevice
sample_defaults:
  threads: $nThreads
# detectors whose hits are not saved in the large productions (as in runParallel.py --simprod)
_drop_hits: &drop_hits [VertexBarrel, VertexEndcap, DCH_v2, SiWrB, SiWrD, MuonTaggerBarrel,
                        MuonTaggerEndcap_positive, MuonTaggerEndcap_negative, LumiCal]
samples:
EOF

# Samples
nsamples=0
add_sample() {
    cat >> $config
    nsamples=$((nsamples + 1))
}
if (( doClustersForPhotonIDTraining > 0 || doClustersForMVATraining > 0 || doMVATraining > 0 || doPhotonIDTraining > 0 )); then
    # photons and pi0s for the training of the MVA calibration (photons only) and of the photon ID, momentum uniform in
    # log(p): runParallel.py --nEvt 300000 --particles gamma pi0 --simprod/--recprod --thetaMinMax 40 140
    add_sample <<EOF
  training:
    particles: [gamma, pi0]
    energy_range: [100, 105000]
    energy_distribution: log
    theta_range: [40, 140]
    events: 300000
    drop_hits: *drop_hits
    reco: true
EOF
fi
if (( doProductionSim > 0 || doProductionReco > 0 )); then
    # generic production of photons, momentum uniform in log(p):
    # runParallel.py --nEvt 300000 --particles gamma --simprod/--recprod --thetaMinMax 40 140
    add_sample <<EOF
  production:
    particles: [gamma]
    energy_range: [100, 105000]
    energy_distribution: log
    theta_range: [40, 140]
    events: 300000
    drop_hits: *drop_hits
    reco: $(yesno $doProductionReco)
EOF
fi
if (( doClustersForMVATraining > 0 || doMVATraining > 0 )); then
    # photons above 105 GeV for the MVA calibration up to 200 GeV, with the same number of photons per unit of log(E)
    # as training: runParallel.py --nEvt 28000 --particles gamma --simprod/--recprod --thetaMinMax 40 140
    # --energyMinMax 105000 200000
    add_sample <<EOF
  training_highE:
    particles: [gamma]
    energy_range: [105000, 200000]
    energy_distribution: log
    theta_range: [40, 140]
    events: 28000
    drop_hits: *drop_hits
    reco: true
EOF
fi
if (( doClustersForMVAEvaluation > 0 || doMVAEvaluation > 0 || doClustersWithCalibrations > 0 || doMVAEvaluationReco > 0 )); then
    # runParallel.py --nEvt 5000 --particles gamma --energies 300 ... 180000 --clusters
    # (only simulated if the clusters with calibrations are made without the clusters for the evaluation)
    add_sample <<EOF
  clusters:
    particles: [gamma]
    energies: [300, 500, 1000, 5000, 10000, 15000, 20000, 30000, 50000, 75000, 100000, 135000, 180000]
    events: 5000
    reco: $(yesno $((doClustersForMVAEvaluation + doMVAEvaluation)))
EOF
fi
if (( doClustersWithCalibrations > 0 || doMVAEvaluationReco > 0 )); then
    # runParallel.py ... --clusters --simInput $runname/clusters --calibrateClusters --runPhotonID
    add_sample <<EOF
  clusters_smallSWcluster:
    sim_from: clusters
    reco: true
    reco_args: "--calibrateClusters --runPhotonID"
EOF
fi
if (( doSimulation > 0 || doReconstruction > 0 )); then
    # gamma, 10 GeV, 155-170 degrees, 10 events (--sim, then --reco)
    add_sample <<EOF
  reconstruction:
    particles: [gamma]
    energies: [10000]
    theta_range: [155, 170]
    events: 10
    reco: $(yesno $doReconstruction)
EOF
fi
if (( doPhotonIDEvaluation > 0 )); then
    # photons and pi0s independent of the training sample, reconstructed with the MVA calibration, the photon ID and
    # TRAPPIST (which needs the reconstruction of resolved pi0s)
    add_sample <<EOF
  photonid_evaluation:
    particles: [gamma, pi0]
    energy_range: [100, 105000]
    theta_range: [40, 140]
    events: 20000
    drop_hits: *drop_hits
    reco: true
    reco_args: "--calibrateClusters --runPhotonID --reconstructPi0s true --runTRAPPIST"
EOF
fi
(( nsamples == 0 )) && echo "  {}" >> $config

if (( ${#targets[@]} > 0 || ${#mvatargets[@]} > 0 || ${#photonidtargets[@]} > 0 || nsamples > 0 )); then
    echo "Running the workflow for the calibration steps [${targets[*]}], the MVA steps [${mvatargets[*]}], the photon ID steps [${photonidtargets[*]}] and $nsamples samples..."
    log=$runname/log/workflow.log
    # printf %q quotes the options, e.g. --config 'calibration={...}', since exec_cmd evaluates the command (only if
    # there are options: without arguments printf %q gives '', an empty argument, which Snakemake would take as a
    # second configuration file after --configfile)
    options=""
    (( $# > 0 )) && options=$(printf '%q ' "$@")
    exec_cmd "$workflowdir/run.sh --configfile $config $options" "$log"
    # dry run: print the number of jobs of each rule
    for arg in "$@"; do
	if [ "$arg" = "-n" ] || [ "$arg" = "--dry-run" ] || [ "$arg" = "--dryrun" ]; then
	    sed -n '/^Job stats/,/^$/{p;/^$/q}' "$log"
	    break
	fi
    done
fi

