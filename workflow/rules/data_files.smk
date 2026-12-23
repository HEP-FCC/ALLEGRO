# data_files.smk
# files of the data folder read by some options of the reconstruction, besides the neighbour and noise maps made by
# maps.smk: models of the ML tools (MVA calibration of the clusters, photon ID, TRAPPIST, GGTF) and crosstalk map
#
# With the data folder of the workflow (reco: maps: true), the files needed by the options of the reconstruction of a
# sample (--calibrateClusters, --runPhotonID, --runTRAPPIST, --runTrkFinder, --addCrosstalk) are inputs of its jobs:
# - the models trained by the workflow, with reco: data_from_workflow: [mva, photonid]: the data folder has links to
#   the models of <outdir>/mva/models (mva.smk) and <outdir>/photonid/models (photonid.smk), for the cluster
#   collections trained there (EMBCaloClusters for the files of the sliding-window clusters, EMBCaloTopoClusters for
#   those of the topo clusters); the reconstruction is then run again when the models change;
# - the other files are downloaded from the web site of FCCSW, as by the test of the ALLEGRO reconstruction in
#   FCC-config (reco: data_files_url); other files can be added with reco: data_files: [<name>, ...]. A file already
#   in the data folder (e.g. a model copied there by hand) is not downloaded again.
# This file is included after mva.smk and photonid.smk, whose models it uses.

DATA_FILES_URL = RECO_CFG.get("data_files_url") or \
    f"https://fccsw.web.cern.ch/fccsw/filesForSimDigiReco/ALLEGRO/ALLEGRO_{DETECTOR_VERSION}"
RECO_DATA_FILES = {
    "calibrateClusters": ["lgbm_calibration-CaloClusters.onnx", "lgbm_calibration-CaloTopoClusters.onnx"],
    "runPhotonID": [f"bdt-photonid-{kind}-EMBCalo{clusters}Clusters.{ext}" for clusters in ("", "Topo")
                    for kind, ext in (("settings", "json"), ("weights", "onnx"))],
    "runTRAPPIST": ["TRAPPIST_SWclustering.onnx", "TRAPPIST_topoclustering.onnx"],
    "addCrosstalk": ["xtalk_neighbours_map_ecalB_thetamodulemerged.root"],
    "runTrkFinder": ["SimpleGatrIDEAv3o1.onnx"],
    "runTrkFitter": ["SimpleGatrIDEAv3o1.onnx"],
}

# files of the data folder that are models trained by the workflow (reco: data_from_workflow), {name: model}
DATA_FROM_WORKFLOW_STEPS = ["mva", "photonid"]
DATA_FROM_WORKFLOW = set(RECO_CFG.get("data_from_workflow") or [])
if DATA_FROM_WORKFLOW - set(DATA_FROM_WORKFLOW_STEPS):
    raise ValueError(f"reco: data_from_workflow: unknown steps {sorted(DATA_FROM_WORKFLOW - set(DATA_FROM_WORKFLOW_STEPS))} "
                     f"(the steps are {', '.join(DATA_FROM_WORKFLOW_STEPS)})")
WORKFLOW_DATA_FILES = {}
if "mva" in DATA_FROM_WORKFLOW:
    for _clusters, _name in [("EMBCaloClusters", "CaloClusters"), ("EMBCaloTopoClusters", "CaloTopoClusters")]:
        if _clusters in MVA_CLUSTERS:
            WORKFLOW_DATA_FILES[f"lgbm_calibration-{_name}.onnx"] = mva_models("onnx")[MVA_CLUSTERS.index(_clusters)]
if "photonid" in DATA_FROM_WORKFLOW:
    for _clusters in ["EMBCaloClusters", "EMBCaloTopoClusters"]:
        if _clusters in PHOTONID_CLUSTERS:
            for _kind, _ext in [("settings", "json"), ("weights", "onnx")]:
                WORKFLOW_DATA_FILES[f"bdt-photonid-{_kind}-{_clusters}.{_ext}"] = photonid_model(_kind, _clusters)

# URL of each file to download (the GGTF model is in the folder of IDEA)
DATA_FILE_URLS = {f: f"{DATA_FILES_URL}/{f}" for files in RECO_DATA_FILES.values() for f in files}
DATA_FILE_URLS["SimpleGatrIDEAv3o1.onnx"] = "https://fccsw.web.cern.ch/fccsw/filesForSimDigiReco/IDEA/IDEA_o1_v03/SimpleGatrIDEAv3o1.onnx"
DATA_FILE_URLS.update({f: f"{DATA_FILES_URL}/{f}" for f in RECO_CFG.get("data_files") or []})
for _name in WORKFLOW_DATA_FILES:
    DATA_FILE_URLS.pop(_name, None)


def reco_option_enabled(args, option):
    """Whether a boolean option of run_digi_reco.py is enabled in its arguments: --option, --option true/false or
    --option=true/false, the last one counting (as for argparse); all these options are disabled by default"""
    enabled = False
    tokens = shlex.split(args)
    for i, tok in enumerate(tokens):
        name, _, value = tok.partition("=")
        if name != f"--{option}":
            continue
        if not value and i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
            value = tokens[i + 1]
        enabled = value.lower() not in ("no", "false", "f", "n", "0") if value else True
    return enabled


def sample_reco_args(name):
    """Arguments of run_digi_reco.py for the reconstruction of a sample: reco: args, then reco_args of the sample"""
    return RECO_CFG.get("args", "") + " " + sample_cfg(name).get("reco_args", "")


def sample_reco_option(name, option):
    """Whether a boolean option of run_digi_reco.py (e.g. runPhotonID) is enabled in the reconstruction of a sample"""
    return reco_option_enabled(sample_reco_args(name), option)


def reco_data_files(wc):
    """Files of the data folder of the workflow needed by the options of the reconstruction of a sample (see above)"""
    if not (RECO_CFG.get("maps") and reco_data_folder(wc.sample) == os.path.abspath(DATA_DIR) + "/"):
        return []
    args = sample_reco_args(wc.sample)
    files = [f for option, names in RECO_DATA_FILES.items() if reco_option_enabled(args, option) for f in names]
    files += RECO_CFG.get("data_files") or []
    return sorted(f"{DATA_DIR}/{f}" for f in set(files))


rule reco_data_file:
    # Download of a file of the data folder (see above). localrule: it runs where Snakemake runs, which has access to
    # the network also when the jobs run on a batch system; the file is written under a temporary name and renamed at
    # the end, so that an interrupted download does not leave a truncated file.
    output:
        f"{DATA_DIR}/{{dfile}}",
    wildcard_constraints:
        dfile="|".join(f.replace(".", r"\.") for f in DATA_FILE_URLS),
    params:
        url=lambda wc: DATA_FILE_URLS[wc.dfile],
    localrule: True
    run:
        import shutil
        import urllib.request
        try:
            with urllib.request.urlopen(params.url, timeout=60) as r, open(output[0] + ".part", "wb") as f:
                shutil.copyfileobj(r, f)
        except Exception as e:
            raise RuntimeError(f"cannot download {params.url}: {e}")
        os.replace(output[0] + ".part", output[0])


rule workflow_data_file:
    # Link in the data folder to a model trained by the workflow (reco: data_from_workflow), with the name expected by
    # the reconstruction. A file already there with this name (e.g. downloaded before) is replaced by the link.
    input:
        lambda wc: WORKFLOW_DATA_FILES[wc.wfile],
    output:
        f"{DATA_DIR}/{{wfile}}",
    wildcard_constraints:
        wfile="|".join(f.replace(".", r"\.") for f in WORKFLOW_DATA_FILES) or "no-file-from-the-workflow",
    localrule: True
    shell:
        "ln -sfr {input} {output}"
