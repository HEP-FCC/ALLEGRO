# mva.smk
# MVA calibration of the energy of the clusters, with the scripts of mva_cluster_calibrations (LightGBM BDT whose
# inputs are the cluster energy and the fractions of energy in the layers, and whose target is Etrue/Ecluster):
#
#   training sample (reco) -> mva_train    -> <outdir>/mva/models/lgbm_calibration-<clusters>-energy-0-1000<suffix>.{onnx,txt,json}
#   evaluation sample (reco) + models -> mva_evaluate -> <outdir>/mva/data/<label><suffix>_with_fitparams.json
#   reco evaluation sample (reco with --calibrateClusters) -> mva_evaluate_reco
#       -> <outdir>/mva/evaluation_reco/<label><suffix>_reco.json
#
# The training sample has a continuous energy spectrum (e.g. photons with energy_range), the evaluation sample has
# fixed energies (energies: [...]) at one angle and for one particle type. Both are samples of the configuration
# ("samples"), named in mva: training_sample and mva: evaluation_sample. The training can use several samples (e.g.
# a common one with the photon ID up to 105 GeV and a smaller one at higher energies), and only some of their
# particles (mva: training_particles, e.g. [gamma] for a sample of photons and pi0s: train_calibration.py takes as
# true energy that of the particle with the highest momentum, whatever its type).
# The scripts write in models/, plots/ and data/ of the directory where they run: here <outdir>/mva, so that the
# evaluation reads the models of the training. The plots (training history, feature importance, response and
# resolution vs energy, fits at each energy) are in <outdir>/mva/plots.
# mva_evaluate applies the models in Python (test_calibration.py) to the clusters before the calibration.
# mva_evaluate_reco (evaluate_calibration_reco.py) uses instead the clusters calibrated in the reconstruction by
# CalibrateCaloClusters (Calibrated<clusters>), in a sample with fixed energies reconstructed with --calibrateClusters,
# named in mva: reco_evaluation_sample (e.g. clusters_smallSWcluster, which reconstructs the simulation of clusters):
# it evaluates the model used by the reconstruction of that sample (the model trained here with reco:
# data_from_workflow: [mva], otherwise that of FCCSW). In the first case, and if mva_evaluate also runs, its results
# are shown in the plots of mva_evaluate_reco: on the same events the two must agree. The plots are in
# <outdir>/mva/evaluation_reco/plots.
#
# LightGBM is not in the Key4hep stack: the scripts run with the Python of the virtual environment of
# mva_cluster_calibrations (created with its setup.sh), or of mva: python. The jobs start in the Key4hep environment
# (see common.smk), whose Python variables are removed for this other Python (and restored by getMetaData.sh).

MVA_CFG = config.get("mva") or {}
MVA_DIR = f"{OUTDIR}/mva"
MVA_SCRIPTS = ALLEGRO_DIR / "mva_cluster_calibrations"
MVA_PYTHON = MVA_CFG.get("python") or str(MVA_SCRIPTS / "venv/bin/python")
MVA_CLUSTERS = MVA_CFG.get("clusters") or ["EMBCaloClusters"]
MVA_SUFFIX = MVA_CFG.get("suffix") or ""
MVA_LABEL = MVA_CFG.get("label") or "calibration"
# command running a script of mva_cluster_calibrations with the Python of its virtual environment (the Python
# variables of Key4hep are saved for getMetaData.sh, which reads the metadata of the files with podio)
MVA_RUN = ("KEY4HEP_SAVED_PYTHONPATH=$PYTHONPATH KEY4HEP_SAVED_LD_LIBRARY_PATH=$LD_LIBRARY_PATH "
           f"env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH {MVA_PYTHON} -u")


def mva_extra_features():
    # theta and the position in the cell as extra inputs (accepted by CalibrateCaloClusters since k4RecCalorimeter
    # v0.1.0pre19)
    return "--extra-features" if MVA_CFG.get("extra_features", False) else "--no-extra-features"


def mva_models(ext):
    return [f"{MVA_DIR}/models/lgbm_calibration-{c}-energy-0-1000{MVA_SUFFIX}.{ext}" for c in MVA_CLUSTERS]


def mva_sample(key, name=None):
    name = name or MVA_CFG.get(key)
    if not name or name not in (config.get("samples") or {}):
        raise ValueError(f"mva: {key}: {name} is not one of the samples of the configuration")
    if not has_reco(name):
        raise ValueError(f"mva: {key}: the sample {name} must be reconstructed (reco: true)")
    if key == "reco_evaluation_sample" and not sample_reco_option(name, "calibrateClusters"):
        raise ValueError(f"mva: {key}: the sample {name} must be reconstructed with the MVA calibration "
                         "(reco_args: --calibrateClusters)")
    return name


def mva_training_samples():
    """Names of the samples of mva: training_sample (one name or a list), after checking them"""
    names = MVA_CFG.get("training_sample")
    names = names if isinstance(names, (list, tuple)) else [names]
    return [mva_sample("training_sample", name) for name in names]


def mva_reco_files(name, particles=None):
    """Reconstructed files of a sample: one per point, or those of the single jobs with merge_reco: false; only the
    points of the given particles if particles is not empty"""
    points = list(reco_table(name))
    if particles:
        table = sim_table(sim_sample(name))
        points = [p for p in points if table[p]["point"].get("particle") in particles]
        if not points:
            raise ValueError(f"mva: the sample {name} has none of the training_particles {list(particles)}")
    if merges_reco(name):
        return [f"{OUTDIR}/{name}/reco/{p}.root" for p in points]
    return [f for p in points for f in chunk_files("reco", name, p)]


def mva_training_files():
    """Reconstructed files of the training: those of the points of mva: training_particles of all the training
    samples"""
    particles = MVA_CFG.get("training_particles") or []
    return [f for name in mva_training_samples() for f in mva_reco_files(name, particles)]


def mva_reco_log(name):
    """Log of the first reconstruction job of a sample"""
    return f"{OUTDIR}/{name}/logs/reco/{next(iter(reco_table(name)))}/chunk0.log"


def mva_evaluation_points(key="evaluation_sample"):
    """Energies (MeV) of the evaluation sample (or of the reco evaluation sample), and the name of its reconstructed
    files with {energy} in place of the energy, after checking that the sample has one particle, one angle and fixed
    energies"""
    name = mva_sample(key)
    if not merges_reco(name):
        raise ValueError(f"mva: {key}: the reconstruction of {name} must be merged (merge_reco: true)")
    points = [entry["point"] for entry in sim_table(sim_sample(name)).values()]
    if len({p["particle"] for p in points}) != 1 or len({(p["tmin"], p["tmax"]) for p in points}) != 1:
        raise ValueError(f"mva: {key}: {name} must have one particle and one angle (or theta range)")
    if any(p["emin"] is None or p["emin"] != p["emax"] for p in points):
        raise ValueError(f"mva: {key}: {name} must have fixed energies (energies: [...])")
    energies = sorted(p["emin"] for p in points)
    # the names of the points are <particle>_E<energy>_th<theta>, see sim_table
    pattern = f"{OUTDIR}/{name}/reco/{points[0]['name'].replace('_E' + str(points[0]['emin']) + '_', '_E{energy}_')}.root"
    return energies, pattern


def mva_evaluation():
    """Results of mva_evaluate"""
    return f"{MVA_DIR}/data/{MVA_LABEL}{MVA_SUFFIX}_with_fitparams.json"


def mva_evaluation_reco():
    """Results of mva_evaluate_reco"""
    return f"{MVA_DIR}/evaluation_reco/{MVA_LABEL}{MVA_SUFFIX}_reco.json"


def mva_evaluation_to_compare():
    """Results of mva_evaluate, shown by mva_evaluate_reco when both evaluate the models trained here (see above)"""
    if "evaluate" in (MVA_CFG.get("targets") or []) and "mva" in DATA_FROM_WORKFLOW:
        return [mva_evaluation()]
    return []


def mva_targets():
    """Files of the steps listed in mva: targets: (train, evaluate, evaluate_reco)"""
    steps = {
        "train": lambda: mva_models("onnx"),
        "evaluate": lambda: [mva_evaluation()],
        "evaluate_reco": lambda: [mva_evaluation_reco()],
    }
    targets = []
    for step in MVA_CFG.get("targets") or []:
        if step not in steps:
            raise ValueError(f"mva: targets: unknown step {step} (the steps are {', '.join(steps)})")
        targets += steps[step]()
    if targets and not os.path.exists(MVA_PYTHON):
        raise ValueError(f"mva: {MVA_PYTHON} not found: create the virtual environment with "
                         f"'cd {MVA_SCRIPTS} && source setup.sh', or give its Python with mva: python")
    return targets


rule mva_train:
    # Training of one BDT per cluster collection on the clusters of the training sample. The script also plots the
    # training history and the importance of the input features, and saves the inputs in data/.
    input:
        reco=lambda wc: mva_training_files(),
    output:
        onnx=mva_models("onnx"),
        txt=mva_models("txt"),
        # information about the training: samples, reconstruction (Key4hep stack, options of the clustering), settings
        json=mva_models("json"),
    log:
        f"{MVA_DIR}/logs/train.log",
    benchmark:
        f"{MVA_DIR}/benchmarks/train.tsv"
    threads: lambda wc: int(MVA_CFG.get("threads", 8))
    resources:
        mem_mb=lambda wc: int(MVA_CFG.get("mem_mb", 16000)),
    params:
        device=MVA_CFG.get("device", "cpu"),
        extra=mva_extra_features(),
        # log of one reconstruction job, from which the script prints the settings of the clustering (a log is not
        # an output known to Snakemake, so it is not an input: it is used if it exists)
        recolog=lambda wc: mva_reco_log(mva_training_samples()[0]),
    shell:
        # the paths are made absolute, since the script runs in the directory of its outputs
        "mkdir -p {MVA_DIR}/models {MVA_DIR}/plots {MVA_DIR}/data; "
        "LOG=$(realpath {log}); INPUTS=$(realpath {input.reco}); "
        "RECOLOG=; [ -f {params.recolog} ] && RECOLOG=\"--log $(realpath {params.recolog})\"; "
        "cd {MVA_DIR} && OMP_NUM_THREADS={threads} {MVA_RUN} {MVA_SCRIPTS}/train_calibration.py --input $INPUTS "
        "$RECOLOG --clusters {MVA_CLUSTERS} --suffix '{MVA_SUFFIX}' --data-dir data --device {params.device} "
        "{params.extra} &> $LOG"


rule mva_evaluate:
    # Response and resolution of the clusters before and after the calibration at each energy of the evaluation
    # sample (Gaussian fits), and fit of the resolution vs energy. The results are also saved in data/<label>*.json.
    input:
        models=mva_models("onnx"),
        reco=lambda wc: mva_reco_files(mva_sample("evaluation_sample")),
    output:
        json=mva_evaluation(),
    log:
        f"{MVA_DIR}/logs/evaluate.log",
    benchmark:
        f"{MVA_DIR}/benchmarks/evaluate.tsv"
    resources:
        mem_mb=lambda wc: int(MVA_CFG.get("mem_mb", 16000)),
    params:
        points=lambda wc: mva_evaluation_points(),
        particle=lambda wc: next(iter(sim_table(sim_sample(mva_sample("evaluation_sample"))).values()))["point"]["particle"],
        extra=mva_extra_features(),
    shell:
        "mkdir -p {MVA_DIR}/plots {MVA_DIR}/data; LOG=$(realpath {log}); "
        "PATTERN=$(realpath -m {params.points[1]}); "
        "cd {MVA_DIR} && {MVA_RUN} {MVA_SCRIPTS}/test_calibration.py --input-pattern \"$PATTERN\" "
        "--energies {params.points[0]} --particle {params.particle} --clusters {MVA_CLUSTERS} --label {MVA_LABEL} "
        "--suffix '{MVA_SUFFIX}' {params.extra} &> $LOG"


rule mva_evaluate_reco:
    # Response and resolution of the clusters before and after the calibration in the reconstruction, at each energy
    # of the reco evaluation sample (Gaussian fits as in test_calibration.py), and fit of the resolution vs energy.
    input:
        reco=lambda wc: mva_reco_files(mva_sample("reco_evaluation_sample")),
        script=MVA_SCRIPTS / "evaluate_calibration_reco.py",
        compare=lambda wc: mva_evaluation_to_compare(),
    output:
        json=mva_evaluation_reco(),
    log:
        f"{MVA_DIR}/logs/evaluate_reco.log",
    benchmark:
        f"{MVA_DIR}/benchmarks/evaluate_reco.tsv"
    resources:
        mem_mb=lambda wc: int(MVA_CFG.get("mem_mb", 16000)),
    params:
        points=lambda wc: mva_evaluation_points("reco_evaluation_sample"),
        compare=lambda wc, input: f"--compare {os.path.abspath(input.compare[0])}" if input.compare else "",
    shell:
        "LOG=$(realpath -m {log}); PATTERN=$(realpath -m {params.points[1]}); "
        "{MVA_RUN} {input.script} --input-pattern \"$PATTERN\" --energies {params.points[0]} "
        "--clusters {MVA_CLUSTERS} --label {MVA_LABEL}{MVA_SUFFIX} {params.compare} "
        "--outdir $(realpath -m {MVA_DIR}/evaluation_reco) &> $LOG"
