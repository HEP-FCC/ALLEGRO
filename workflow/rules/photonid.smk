# photonid.smk
# BDT for the photon/pi0 discrimination of the clusters of the ECAL barrel (photon ID), with the scripts of
# pi0_photon_identification/bdt (LightGBM BDT whose inputs are the cluster energy and the shower shape parameters):
#
#   training sample (reco) -> photonid_train -> <outdir>/photonid/models/bdt-photonid-{settings,weights}-<clusters>.{json,onnx}
#
# One job per cluster collection. The training sample has photons and pi0s (e.g. particles: [gamma, pi0] with an
# energy_range), whose reconstruction includes the shower shape parameters of the clusters (Augmented<clusters>); it
# is a sample of the configuration ("samples"), named in photonid: training_sample. The settings file of a model also
# contains information about the training (trainingInfo: input files, numbers of clusters, AUC, pi0 efficiency at fixed
# photon efficiency, software versions). The plots (training history, feature importance, BDT score, ROC curve) are in
# <outdir>/photonid/plots. With reco: data_from_workflow: [photonid] the models are used by the reconstruction of the
# samples with --runPhotonID (see data_files.smk).
#
# LightGBM is not in the Key4hep stack: the script runs with the Python of a virtual environment, as the MVA calibration
# (mva.smk): that of pi0_photon_identification/bdt (created with its setup.sh) if it exists, otherwise that of
# mva_cluster_calibrations (same packages), or that of photonid: python.

PHOTONID_CFG = config.get("photonid") or {}
PHOTONID_DIR = f"{OUTDIR}/photonid"
PHOTONID_SCRIPTS = Path(PHOTONID_CFG.get("scripts") or ALLEGRO_DIR / "pi0_photon_identification" / "bdt")
PHOTONID_PYTHON = PHOTONID_CFG.get("python") or next(
    (p for p in [str(PHOTONID_SCRIPTS / "venv/bin/python"), MVA_PYTHON] if os.path.exists(p)), str(PHOTONID_SCRIPTS / "venv/bin/python"))
PHOTONID_CLUSTERS = PHOTONID_CFG.get("clusters") or ["EMBCaloClusters", "EMBCaloTopoClusters"]
# the same command as MVA_RUN (mva.smk) with the Python of the photon ID
PHOTONID_RUN = MVA_RUN.replace(MVA_PYTHON, PHOTONID_PYTHON)


def photonid_model(kind, clusters):
    """File of the model of a cluster collection read by the reconstruction: settings (json) or weights (onnx)"""
    return f"{PHOTONID_DIR}/models/bdt-photonid-{kind}-{clusters}.{'json' if kind == 'settings' else 'onnx'}"


def photonid_reco_files(particle):
    """Reconstructed files of the points of the training sample with the given particle (gamma or pi0)"""
    name = PHOTONID_CFG.get("training_sample")
    if not name or name not in (config.get("samples") or {}):
        raise ValueError(f"photonid: training_sample: {name} is not one of the samples of the configuration")
    if not has_reco(name):
        raise ValueError(f"photonid: training_sample: the sample {name} must be reconstructed (reco: true)")
    points = [p for p, entry in sim_table(sim_sample(name)).items() if entry["point"].get("particle") == particle]
    if not points:
        raise ValueError(f"photonid: training_sample: the sample {name} has no {particle} (particles: [gamma, pi0])")
    if merges_reco(name):
        return [f"{OUTDIR}/{name}/reco/{p}.root" for p in points]
    return [f for p in points for f in chunk_files("reco", name, p)]


def photonid_targets():
    """Files of the steps listed in photonid: targets: (train)"""
    targets = []
    for step in PHOTONID_CFG.get("targets") or []:
        if step != "train":
            raise ValueError(f"photonid: targets: unknown step {step} (the only step is train)")
        targets += [photonid_model(kind, c) for c in PHOTONID_CLUSTERS for kind in ("settings", "weights")]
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
    shell:
        # the jobs of the cluster collections write in the same directories (models/ and plots/, with the collection in
        # the names of the files): --overwriteDir lets the script use an existing directory
        "LOG=$(realpath -m {log}); GAMMA=$(realpath {input.gamma}); PI0=$(realpath {input.pi0}); "
        "set -- {params.erange}; "
        "OMP_NUM_THREADS={threads} {PHOTONID_RUN} {input.script} --clusters {wildcards.clusters} --gamma $GAMMA "
        "--pi0 $PI0 --emin $1 --emax $2 --device {params.device} --splitSeed {params.seed} {params.training_params} "
        "--outdir $(realpath -m {PHOTONID_DIR}) --overwriteDir &> $LOG"
