# photonid.smk
# BDT for the photon/pi0 discrimination of the clusters of the ECAL barrel (photon ID), with the scripts of
# pi0_photon_identification/bdt (LightGBM BDT whose inputs are the cluster energy and the shower shape parameters):
#
#   training sample (reco) -> photonid_train -> <outdir>/photonid/models/bdt-photonid-{settings,weights}-<clusters>.{json,onnx}
#   evaluation sample (reco with --runPhotonID) -> photonid_evaluate
#       -> <outdir>/photonid/evaluation/bdt-photonid-performance-<clusters>.json
#   evaluation sample (reco with --reconstructPi0s --runTRAPPIST) -> photonid_evaluate
#       -> <outdir>/photonid/evaluation/trappist-performance-<clusters>.json
#
# One job per cluster collection. The training sample has photons and pi0s (e.g. particles: [gamma, pi0] with an
# energy_range), whose reconstruction includes the shower shape parameters of the clusters (Augmented<clusters>); it
# is a sample of the configuration ("samples"), named in photonid: training_sample. The settings file of a model also
# contains information about the training (trainingInfo: input files, numbers of clusters, AUC, pi0 efficiency at fixed
# photon efficiency, software versions). The plots (training history, feature importance, BDT score, ROC curve) are in
# <outdir>/photonid/plots. With reco: data_from_workflow: [photonid] the models are used by the reconstruction of the
# samples with --runPhotonID (see data_files.smk).
#
# The evaluation (pi0_photon_identification/evaluate_pid.py) measures the performance on another sample of photons and
# pi0s, named in photonid: evaluation_sample, reconstructed with --runPhotonID: it reads the score of the BDT computed
# in the reconstruction by PhotonIDTool, i.e. it evaluates the model used by the reconstruction of that sample (the
# model trained here with reco: data_from_workflow: [photonid], otherwise that of FCCSW). Outputs: AUC, score thresholds
# for given photon efficiencies (photonid: working_points) and photon and pi0 efficiencies vs true energy (photonid:
# evaluation_energy_bins), in the JSON file and in the plots of <outdir>/photonid/evaluation/plots.
# With photonid: evaluation_methods including trappist, the same script evaluates TRAPPIST on the same sample, which
# must also be reconstructed with --reconstructPi0s --runTRAPPIST: TRAPPIST is not trained here, its models are those
# of FCCSW (downloaded in the data folder, see data_files.smk). TRAPPIST is applied only to the clusters not paired into
# resolved pi0s, so the results are those of the chain pairing + TRAPPIST (the JSON file also gives the AUC of TRAPPIST
# alone); with both methods, the ROC curve of the BDT is drawn with that of TRAPPIST.
#
# LightGBM is not in the Key4hep stack: the scripts run with the Python of a virtual environment, as the MVA calibration
# (mva.smk): that of pi0_photon_identification/bdt (created with its setup.sh) if it exists, otherwise that of
# mva_cluster_calibrations (same packages), or that of photonid: python.

PHOTONID_CFG = config.get("photonid") or {}
PHOTONID_DIR = f"{OUTDIR}/photonid"
PHOTONID_SCRIPTS = Path(PHOTONID_CFG.get("scripts") or ALLEGRO_DIR / "pi0_photon_identification" / "bdt")
# the evaluation script, for the BDT and TRAPPIST, is in the directory above that of the BDT
PHOTONID_EVAL_SCRIPT = PHOTONID_SCRIPTS.parent / "evaluate_pid.py"
PHOTONID_PYTHON = PHOTONID_CFG.get("python") or next(
    (p for p in [str(PHOTONID_SCRIPTS / "venv/bin/python"), MVA_PYTHON] if os.path.exists(p)), str(PHOTONID_SCRIPTS / "venv/bin/python"))
PHOTONID_CLUSTERS = PHOTONID_CFG.get("clusters") or ["EMBCaloClusters", "EMBCaloTopoClusters"]
# the same command as MVA_RUN (mva.smk) with the Python of the photon ID
PHOTONID_RUN = MVA_RUN.replace(MVA_PYTHON, PHOTONID_PYTHON)


def photonid_model(kind, clusters):
    """File of the model of a cluster collection read by the reconstruction: settings (json) or weights (onnx)"""
    return f"{PHOTONID_DIR}/models/bdt-photonid-{kind}-{clusters}.{'json' if kind == 'settings' else 'onnx'}"


# photon ID methods evaluated (photonid: evaluation_methods), and the prefix of the names of their outputs
PHOTONID_EVAL_PREFIX = {"bdt": "bdt-photonid", "trappist": "trappist"}
PHOTONID_EVAL_METHODS = PHOTONID_CFG.get("evaluation_methods") or ["bdt"]
if set(PHOTONID_EVAL_METHODS) - set(PHOTONID_EVAL_PREFIX):
    raise ValueError(f"photonid: evaluation_methods: unknown methods {sorted(set(PHOTONID_EVAL_METHODS) - set(PHOTONID_EVAL_PREFIX))} "
                     f"(the methods are {', '.join(PHOTONID_EVAL_PREFIX)})")


def photonid_sample(key):
    """Name of the sample of photonid: training_sample or photonid: evaluation_sample, after checking it"""
    name = PHOTONID_CFG.get(key)
    if not name or name not in (config.get("samples") or {}):
        raise ValueError(f"photonid: {key}: {name} is not one of the samples of the configuration")
    if not has_reco(name):
        raise ValueError(f"photonid: {key}: the sample {name} must be reconstructed (reco: true)")
    if key == "evaluation_sample" and "bdt" in PHOTONID_EVAL_METHODS and not sample_reco_option(name, "runPhotonID"):
        raise ValueError(f"photonid: {key}: the sample {name} must be reconstructed with the photon ID "
                         "(reco_args: --runPhotonID)")
    # TRAPPIST needs the reconstruction of resolved pi0s (--reconstructPi0s, enabled by default in run_digi_reco.py but
    # disabled by reco: args of the workflow)
    if key == "evaluation_sample" and "trappist" in PHOTONID_EVAL_METHODS and not (
            sample_reco_option(name, "runTRAPPIST") and ("--reconstructPi0s" not in sample_reco_args(name)
                                                         or sample_reco_option(name, "reconstructPi0s"))):
        raise ValueError(f"photonid: {key}: the sample {name} must be reconstructed with TRAPPIST "
                         "(reco_args: --reconstructPi0s true --runTRAPPIST)")
    return name


def photonid_reco_files(particle, key="training_sample"):
    """Reconstructed files of the points of the training (or evaluation) sample with the given particle (gamma or pi0)"""
    name = photonid_sample(key)
    points = [p for p, entry in sim_table(sim_sample(name)).items() if entry["point"].get("particle") == particle]
    if not points:
        raise ValueError(f"photonid: {key}: the sample {name} has no {particle} (particles: [gamma, pi0])")
    if merges_reco(name):
        return [f"{OUTDIR}/{name}/reco/{p}.root" for p in points]
    return [f for p in points for f in chunk_files("reco", name, p)]


def photonid_evaluation(clusters, method="bdt"):
    """Results of the evaluation of a photon ID method of a cluster collection"""
    return f"{PHOTONID_DIR}/evaluation/{PHOTONID_EVAL_PREFIX[method]}-performance-{clusters}.json"


def photonid_targets():
    """Files of the steps listed in photonid: targets: (train, evaluate)"""
    steps = {
        "train": lambda: [photonid_model(kind, c) for c in PHOTONID_CLUSTERS for kind in ("settings", "weights")],
        "evaluate": lambda: [photonid_evaluation(c, m) for c in PHOTONID_CLUSTERS for m in PHOTONID_EVAL_METHODS],
    }
    targets = []
    for step in PHOTONID_CFG.get("targets") or []:
        if step not in steps:
            raise ValueError(f"photonid: targets: unknown step {step} (the steps are {', '.join(steps)})")
        targets += steps[step]()
    if targets and not os.path.exists(PHOTONID_PYTHON):
        raise ValueError(f"photonid: {PHOTONID_PYTHON} not found: create the virtual environment with "
                         f"'cd {PHOTONID_SCRIPTS} && source setup.sh', or give its Python with photonid: python")
    return targets


rule photonid_train:
    # Training of the BDT of one cluster collection on the photons (signal) and pi0s (background) of the training
    # sample, with the leading cluster of each event in the energy range photonid: energy_range (GeV); 15% of the
    # clusters are used to test it.
    input:
        gamma=lambda wc: photonid_reco_files("gamma"),
        pi0=lambda wc: photonid_reco_files("pi0"),
        # the script and its helpers: the models are trained again if they change
        script=PHOTONID_SCRIPTS / "train_BDT.py",
    output:
        settings=photonid_model("settings", "{clusters}"),
        weights=photonid_model("weights", "{clusters}"),
        txt=f"{PHOTONID_DIR}/models/bdt-photonid-weights-{{clusters}}.txt",
    wildcard_constraints:
        clusters="|".join(PHOTONID_CLUSTERS),
    log:
        f"{PHOTONID_DIR}/logs/train_{{clusters}}.log",
    benchmark:
        f"{PHOTONID_DIR}/benchmarks/train_{{clusters}}.tsv"
    threads: lambda wc: int(PHOTONID_CFG.get("threads", 8))
    resources:
        mem_mb=lambda wc: int(PHOTONID_CFG.get("mem_mb", 16000)),
    params:
        erange=lambda wc: " ".join(str(int(e)) for e in PHOTONID_CFG.get("energy_range") or [0, 1000]),
        device=PHOTONID_CFG.get("device", "cpu"),
        seed=PHOTONID_CFG.get("split_seed", 12345),
        # optional JSON file with the parameters of the LightGBM training, instead of those of the script
        training_params=lambda wc: f"--trainingParams {os.path.abspath(PHOTONID_CFG['training_params'])}"
        if PHOTONID_CFG.get("training_params") else "",
        # other options of train_BDT.py (photonid: train_args), e.g. --preselection
        extra=PHOTONID_CFG.get("train_args") or "",
    shell:
        # the jobs of the cluster collections write in the same directories (models/ and plots/, with the collection in
        # the names of the files): --overwriteDir lets the script use an existing directory
        "LOG=$(realpath -m {log}); GAMMA=$(realpath {input.gamma}); PI0=$(realpath {input.pi0}); "
        "set -- {params.erange}; "
        "OMP_NUM_THREADS={threads} {PHOTONID_RUN} {input.script} --clusters {wildcards.clusters} --gamma $GAMMA "
        "--pi0 $PI0 --emin $1 --emax $2 --device {params.device} --splitSeed {params.seed} {params.training_params} "
        "{params.extra} --outdir $(realpath -m {PHOTONID_DIR}) --overwriteDir &> $LOG"


rule photonid_evaluate:
    # Performance of the photon ID (BDT or TRAPPIST, from the prefix of the output) of one cluster collection on the
    # photons (signal) and pi0s (background) of the evaluation sample, with the score computed in its reconstruction
    # (see above): AUC, working points, efficiencies vs true energy. As in the training, the leading cluster of each
    # event is used, in the range of raw energy photonid: energy_range (GeV).
    input:
        gamma=lambda wc: photonid_reco_files("gamma", "evaluation_sample"),
        pi0=lambda wc: photonid_reco_files("pi0", "evaluation_sample"),
        script=PHOTONID_EVAL_SCRIPT,
        # TRAPPIST: the evaluation of the BDT, whose ROC curve is drawn with that of TRAPPIST
        compare=lambda wc: [photonid_evaluation(wc.clusters, "bdt")]
        if wc.prefix == PHOTONID_EVAL_PREFIX["trappist"] and "bdt" in PHOTONID_EVAL_METHODS else [],
    output:
        json=f"{PHOTONID_DIR}/evaluation/{{prefix}}-performance-{{clusters}}.json",
    wildcard_constraints:
        clusters="|".join(PHOTONID_CLUSTERS),
        prefix="|".join(PHOTONID_EVAL_PREFIX.values()),
    log:
        f"{PHOTONID_DIR}/logs/evaluate_{{prefix}}_{{clusters}}.log",
    benchmark:
        f"{PHOTONID_DIR}/benchmarks/evaluate_{{prefix}}_{{clusters}}.tsv"
    resources:
        mem_mb=lambda wc: int(PHOTONID_CFG.get("mem_mb", 16000)),
    params:
        method=lambda wc: {v: k for k, v in PHOTONID_EVAL_PREFIX.items()}[wc.prefix],
        erange=lambda wc: " ".join(str(e) for e in PHOTONID_CFG.get("energy_range") or [0, 1000]),
        # edges of the intervals of true energy (GeV) and photon efficiencies of the working points
        ebins=" ".join(str(e) for e in PHOTONID_CFG.get("evaluation_energy_bins") or [0, 2, 5, 10, 20, 40, 60, 80, 105]),
        effs=" ".join(str(e) for e in PHOTONID_CFG.get("working_points") or [0.8, 0.9, 0.95]),
        compare=lambda wc, input: f"--compare {os.path.abspath(input.compare[0])}" if input.compare else "",
        # other options of evaluate_pid.py (photonid: evaluation_args), e.g. --preselection
        extra=PHOTONID_CFG.get("evaluation_args") or "",
    shell:
        "LOG=$(realpath -m {log}); GAMMA=$(realpath {input.gamma}); PI0=$(realpath {input.pi0}); "
        "set -- {params.erange}; "
        "{PHOTONID_RUN} {input.script} --method {params.method} --clusters {wildcards.clusters} --gamma $GAMMA "
        "--pi0 $PI0 --emin $1 --emax $2 --energyBins {params.ebins} --efficiencies {params.effs} {params.compare} "
        # --label: the names of the outputs do not depend on the options (e.g. -presel with --preselection)
        "{params.extra} --label {wildcards.clusters} --outdir $(realpath -m {PHOTONID_DIR}/evaluation) &> $LOG"
