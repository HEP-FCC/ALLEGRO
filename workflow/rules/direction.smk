# direction.smk
# Photon direction from the clusters of the ECAL barrel, with the scripts of ALLEGRO/direction (see its README):
#
#   S-curve corrections of the cluster position (direction: targets layer_fit, correction, correction_phi):
#     training and evaluation samples -> direction_layer_fit -> results/layer_scurve_<config>[_<sample_tag>][_0to200].json
#     training and evaluation samples -> direction_correction_{theta,phi}
#         -> models/correction_nn_<config>[_phi][_<run_tag>].{onnx,pt}, results/angular_resolution_<config>[_phi][_<run_tag>].json
#         -> direction_raw_spline_nn_{theta,phi} (plot_raw_spline_nn.py: plots/allegro_style/comparison_raw_spline_nn_*)
#   regression of the direction without the origin constraint (targets mlp, transformer, origin_test, summary_plots):
#     samples -> direction_data -> data/direction/<config>_<sample>[_clustercells].npz
#             -> direction_features (inputs of the MLP, also used by the transformer) and direction_cells (cells of the
#                transformer) -> direction_mlp, direction_transformer -> models/direction_{mlp,transformer}_*.pt
#             -> direction_origin_test (all the models on the evaluation sample: results/direction_origin_<config>.txt)
#             -> direction_summary_plots (plots/<config>/direction/summary_*)
#   studies (targets studies, or the name of a study, see DIRECTION_STUDIES): plots and tables of the README
# (paths relative to <outdir>/direction, where the scripts run and write their outputs; logs in <outdir>/direction/logs).
#
# The scripts read the samples from a folder paper_<config>/<folder>/ per sample, with the names of the files of
# runParallel.py: reconstruction_energy_<MeV>_thetaMinMax_<min>_<max>_particle_<particle>.root for the points at fixed
# energy, production_reconstruction_particle_<particle>.root for those with an energy range. The workflow makes this
# tree in <outdir>/direction/samples (rule direction_sample), with links to the reconstructed files of the samples of the
# configuration named in direction: samples ({folder: sample or list of samples}); the points of the same file (e.g.
# a training sample made of two samples, 0.1-105 and 105-200 GeV) are merged with hadd. The folders read by the scripts:
#   training_reconstruction_big (LArPb) or training_reconstruction_big2 (LKrW), or training_reconstruction_0to200 with
#                   high_energy: true, followed by _<sample_tag>: training of the S-curve corrections (photons, energy
#                   range, theta 40-140 degrees)
#   clusters_for_angle_<sample_tag>: evaluation of the corrections (photons at fixed energies, theta 40-140 degrees:
#                   1, 5, 10, 20, 30, 50, 75, 100 GeV, and 135, 180 GeV with high_energy: true; also 0.3 and 0.5 GeV
#                   for the studies)
#   direction_reconstruction: regression of the direction, sample surface (displaced_photons, --mode surface)
#   direction2_reconstruction, direction_vertex_reconstruction: sample mix (displaced_photons, --mode surface with
#                   --startZMax 2900, and --mode vertex)
#   clusters_for_angle_allcells: test of the direction with the origin constraint, all the cells of the ECAL barrel
#                   (--saveCells) of the events of clusters_for_angle_<sample_tag> (e.g. the same sample)
#   clusters_for_angle, clusters_for_angle_recentered[_theta]: variants of the position window compared by the studies
# The samples are reconstructed with linear per-layer theta weights (reco_constants: ecalBarrelThetaWeights:
# [-1, -1, ...]) and, for sample_tag recentered_theta, with the position window re-centred in theta (constant
# recentrePositionWindow of run_digi_reco_common.py), see config/direction.yaml.
#
# The settings of the scripts (at the top of each script) are given on their command line (--set name=value, see
# scurve_common.setting): those of the workflow (config, sample tag, ...) and, on top, those of direction: settings:
# <step>. The scripts run with the Python of the virtual environment of ALLEGRO/direction (made by its setup.sh). The
# trainings of the NNs use the GPU if there is one (the transformer needs one): resources gpu=1 (--resources gpu=1
# runs them one at a time).

import re

DIRECTION_CFG = config.get("direction") or {}
DIRECTION_DIR = f"{OUTDIR}/direction"
DIRECTION_SCRIPTS = Path(DIRECTION_CFG.get("scripts") or ALLEGRO_DIR / "direction")
DIRECTION_PYTHON = DIRECTION_CFG.get("python") or str(DIRECTION_SCRIPTS / "venv/bin/python")
# the Python of the virtual environment, without the Python and the libraries of Key4hep
DIRECTION_RUN = f"env -u PYTHONHOME -u PYTHONPATH -u LD_LIBRARY_PATH {DIRECTION_PYTHON} -u"
DIRECTION_SAMPLES_DIR = f"{DIRECTION_DIR}/samples"

# detector configuration (names of the folders and of the outputs), tag of the samples and of the outputs
DIRECTION_DETECTOR = DIRECTION_CFG.get("config") or "LArPb"
DIRECTION_LABELS = {"LArPb": "LAr/Pb", "LKrW": "LKr/W"}
if DIRECTION_DETECTOR not in DIRECTION_LABELS:
    raise ValueError(f"direction: config must be one of {', '.join(DIRECTION_LABELS)}, not {DIRECTION_DETECTOR}")
DIRECTION_SAMPLE_TAG = DIRECTION_CFG.get("sample_tag", "recentered_theta") or ""
DIRECTION_HIGH_ENERGY = bool(DIRECTION_CFG.get("high_energy", False))
# tag of the S-curve NNs (runTag of s-shape-correction-2d.py): by default that of the final models of the README
DIRECTION_RUN_TAG = (DIRECTION_CFG["run_tag"] or "") if "run_tag" in DIRECTION_CFG else (
    "_".join(t for t in [DIRECTION_SAMPLE_TAG, "layers"] if t) + ("_0to200" if DIRECTION_HIGH_ENERGY else ""))
DIRECTION_FOLDERS = DIRECTION_CFG.get("samples") or {}
DIRECTION_SETTINGS = DIRECTION_CFG.get("settings") or {}


def _tag(tag):
    return f"_{tag}" if tag else ""


DIRECTION_TRAINING_FOLDER = ("training_reconstruction_0to200" if DIRECTION_HIGH_ENERGY else
                             {"LArPb": "training_reconstruction_big", "LKrW": "training_reconstruction_big2"}[DIRECTION_DETECTOR]) \
    + _tag(DIRECTION_SAMPLE_TAG)
DIRECTION_EVALUATION_FOLDER = "clusters_for_angle" + _tag(DIRECTION_SAMPLE_TAG)
DIRECTION_ALLCELLS_FOLDER = "clusters_for_angle_allcells"
DIRECTION_PRODUCTION_FILE = "production_reconstruction_particle_gamma.root"
# folders of the samples of the regression of the direction (direction-data.py)
DIRECTION_DATA_FOLDERS = {"surface": ["direction_reconstruction"],
                          "mix": ["direction2_reconstruction", "direction_vertex_reconstruction"]}


def direction_evaluation_file(energy):
    """File of the evaluation sample at an energy in GeV, as read by the scripts"""
    return f"reconstruction_energy_{round(energy*1000)}_thetaMinMax_40.0_140.0_particle_gamma.root"


# evaluation energies of s-shape-correction-2d.py (GeV)
DIRECTION_EVALUATION_ENERGIES = [1, 5, 10, 20, 30, 50, 75, 100] + ([135, 180] if DIRECTION_HIGH_ENERGY else [])

# Runs of direction-mlp.py and direction-transformer.py: {label: settings}. The labels are those of the tables of
# direction-origin-test.py and of the approaches of direction-summary-plots.py. By default, the models of the summary
# plots of the README.
DIRECTION_MLP_DEFAULTS = dict(sample="mix", cellTag="_clustercells", runTag="_nu", layerNu=True)
DIRECTION_TRANSFORMER_DEFAULTS = dict(sample="mix", runTag="", layerNu=False, nCells=384)
DIRECTION_MLP_RUNS = DIRECTION_CFG.get("mlp") or {
    "MLP+nu surface2 zrefl (cluster cells)": dict(sample="mix", cellTag="_clustercells", layerNu=True,
                                                  augmentZReflection=True, trainSources=[0], runTag="_nu_surface2_zrefl"),
}
DIRECTION_TRANSFORMER_RUNS = DIRECTION_CFG.get("transformer") or {
    "transformer surface2 zrefl (all cells)": dict(sample="mix", augmentZReflection=True, trainSources=[0],
                                                   runTag="_surface2_zrefl"),
    "transformer mix zrefl (all cells)": dict(sample="mix", augmentZReflection=True, runTag="_zrefl"),
}


def _runs(runs, defaults, name):
    """{name of the outputs: (label, settings with the defaults)} of the runs of a script"""
    out = {}
    for label, settings in runs.items():
        s = dict(defaults)
        s.update(settings or {})
        if s["sample"] not in DIRECTION_DATA_FOLDERS:
            raise ValueError(f"direction: {label}: sample must be one of {', '.join(DIRECTION_DATA_FOLDERS)}")
        key = name(s)
        if key in out:
            raise ValueError(f"direction: the runs {out[key][0]} and {label} have the same outputs ({key})")
        out[key] = (label, s)
    return out


DIRECTION_MLP = _runs(DIRECTION_MLP_RUNS, DIRECTION_MLP_DEFAULTS, lambda s: f"{s['sample']}{s['cellTag']}{s['runTag']}")
DIRECTION_TRANSFORMER = _runs(DIRECTION_TRANSFORMER_RUNS, DIRECTION_TRANSFORMER_DEFAULTS, lambda s: f"{s['sample']}{s['runTag']}")


def _alternatives(names):
    """Regular expression matching exactly the given names (none if empty)"""
    return "|".join(re.escape(n) for n in names) or "(?!x)x"


# ------------------------------------------------------------------------------------------------------------------
# samples


@functools.lru_cache(maxsize=None)
def direction_folder(folder):
    """Files of a folder of the samples of the scripts: {file name: (reconstructed files, number of events)}"""
    if folder not in DIRECTION_FOLDERS:
        raise ValueError(f"direction: samples: the folder {folder} is needed by the steps of direction: targets, give "
                         "the sample(s) of the configuration to use for it")
    names = DIRECTION_FOLDERS[folder]
    files = {}
    for name in [names] if isinstance(names, str) else names:
        if name not in (config.get("samples") or {}):
            raise ValueError(f"direction: samples: {folder}: {name} is not one of the samples of the configuration")
        if not has_reco(name):
            raise ValueError(f"direction: samples: {folder}: the sample {name} must be reconstructed (reco: true)")
        table = sim_table(sim_sample(name))
        for p in reco_table(name):
            point = table[p]["point"]
            if "particle" not in point:
                raise ValueError(f"direction: samples: {folder}: the sample {name} is not a particle gun")
            if point["emin"] == point["emax"]:
                fname = (f"reconstruction_energy_{point['emin']}_thetaMinMax_{point['tmin']:.1f}_{point['tmax']:.1f}_"
                         f"particle_{point['particle']}.root")
            else:
                fname = f"production_reconstruction_particle_{point['particle']}.root"
            inputs = [f"{OUTDIR}/{name}/reco/{p}.root"] if merges_reco(name) else chunk_files("reco", name, p)
            previous, nevt = files.get(fname, ([], 0))
            files[fname] = (previous + inputs, nevt + table[p]["nevt"])
    return files


def direction_samples(folder, names=None):
    """Files of a folder (all, or those given) in the tree of the samples of the scripts"""
    files = direction_folder(folder)
    names = list(files) if names is None else names
    missing = [n for n in names if n not in files]
    if missing:
        raise ValueError(f"direction: samples: {folder}: the samples {DIRECTION_FOLDERS[folder]} have no point for "
                         f"{', '.join(missing)}")
    return [f"{DIRECTION_SAMPLES_DIR}/paper_{DIRECTION_DETECTOR}/{folder}/{n}" for n in names]


def direction_scurve_samples(evaluation_energies=None):
    """Training file and evaluation files (all, or those at the given energies) of the S-curve corrections"""
    return direction_samples(DIRECTION_TRAINING_FOLDER, [DIRECTION_PRODUCTION_FILE]) + direction_samples(
        DIRECTION_EVALUATION_FOLDER,
        None if evaluation_energies is None else [direction_evaluation_file(e) for e in evaluation_energies])


rule direction_sample:
    # A file of the tree of the samples: link to the reconstructed file of a point, or merge of several (points of
    # several samples, or the files of the jobs with merge_reco: false), with the check of the number of events
    input:
        files=lambda wc: direction_folder(wc.folder)[wc.file][0],
        lib=rules.build_max_tree_size.output,
    output:
        f"{DIRECTION_SAMPLES_DIR}/paper_{DIRECTION_DETECTOR}/{{folder}}/{{file}}",
    wildcard_constraints:
        folder=r"[^/]+",
        file=r"[^/]+\.root",
    log:
        f"{DIRECTION_DIR}/logs/samples/{{folder}}/{{file}}.log",
    params:
        n=lambda wc: len(direction_folder(wc.folder)[wc.file][0]),
        nevt=lambda wc: direction_folder(wc.folder)[wc.file][1],
    shell:
        "if [ {params.n} -eq 1 ]; then ln -sfn $(realpath {input.files}) {output} &> {log}; else "
        "LD_PRELOAD=$(realpath {input.lib}) hadd -f {output} {input.files} &> {log} "
        "|| echo \"WARNING: hadd exited with code $?, checking the output\" >> {log}; "
        "python {WORKFLOW_DIR}/scripts/check_events.py {output} {params.nevt} >> {log} 2>&1; fi"


# ------------------------------------------------------------------------------------------------------------------
# command of the scripts


@functools.lru_cache(maxsize=None)
def direction_script_settings(script):
    """Settings of a script that can be given on its command line (read with setting() in it)"""
    return set(re.findall(r"""setting\(\s*['"](\w+)['"]""", (DIRECTION_SCRIPTS / script).read_text()))


def direction_settings(script, step, settings):
    """--set options of a script: the settings of the workflow that the script has (config, sampleTag, highEnergy),
    the given ones, and on top those of direction: settings: <step>"""
    known = direction_script_settings(script)
    values = {k: v for k, v in dict(config=DIRECTION_DETECTOR, sampleTag=DIRECTION_SAMPLE_TAG,
                                    highEnergy=DIRECTION_HIGH_ENERGY).items() if k in known}
    values.update(settings)
    values.update(DIRECTION_SETTINGS.get(step) or {})
    unknown = sorted(set(values) - known)
    if unknown:
        raise ValueError(f"direction: settings: {step}: {script} has no settings {unknown} (its settings are "
                         f"{sorted(known)})")
    return " ".join(shlex.quote(f"--set={k}={v!r}") for k, v in values.items())


def direction_shell(script):
    """Command of a rule running a script in <outdir>/direction, with the settings in params.settings"""
    # the output folders of the scripts (made by setup.sh in direction/), which some scripts expect to exist
    return ("LOG=$(realpath -m {log}); cd " + DIRECTION_DIR + " && mkdir -p models results plots data && "
            "OMP_NUM_THREADS={threads} " + DIRECTION_RUN + " "
            + str(DIRECTION_SCRIPTS / script) + " --samples-dir " + os.path.abspath(DIRECTION_SAMPLES_DIR)
            + " {params.settings} &> $LOG")


def direction_mem(wc):
    return int(DIRECTION_CFG.get("mem_mb", 32000))


DIRECTION_THREADS = int(DIRECTION_CFG.get("threads", 8))


# ------------------------------------------------------------------------------------------------------------------
# S-curve corrections

DIRECTION_LAYER_FIT = (f"{DIRECTION_DIR}/results/layer_scurve_{DIRECTION_DETECTOR}{_tag(DIRECTION_SAMPLE_TAG)}"
                       f"{'_0to200' if DIRECTION_HIGH_ENERGY else ''}.json")


rule direction_layer_fit:
    # parametrisation of the S-curve of each layer (s-shape-layer-fit.py), on the training sample, with the plots on
    # the evaluation sample
    input:
        samples=lambda wc: direction_scurve_samples(),
        script=DIRECTION_SCRIPTS / "s-shape-layer-fit.py",
    output:
        json=DIRECTION_LAYER_FIT,
        table=DIRECTION_LAYER_FIT.replace("layer_scurve_", "layer_scurve_table_"),
    log:
        f"{DIRECTION_DIR}/logs/layer_fit.log",
    threads: DIRECTION_THREADS
    resources:
        mem_mb=direction_mem,
    params:
        settings=lambda wc: direction_settings("s-shape-layer-fit.py", "layer_fit", {}),
    shell:
        direction_shell("s-shape-layer-fit.py")


def direction_correction(target, kind):
    """Outputs of s-shape-correction-2d.py for a target (theta or phi): model (onnx, pt), splines, results or test
    residuals (input of plot_raw_spline_nn.py), or the flag file of the plots of plot_raw_spline_nn.py"""
    name = f"{DIRECTION_DETECTOR}{'_phi' if target == 'phi' else ''}{_tag(DIRECTION_RUN_TAG)}"
    return {"onnx": f"{DIRECTION_DIR}/models/correction_nn_{name}.onnx",
            "pt": f"{DIRECTION_DIR}/models/correction_nn_{name}.pt",
            "splines": f"{DIRECTION_DIR}/models/corrections_splines_{name}.json",
            "results": f"{DIRECTION_DIR}/results/angular_resolution_{name}.json",
            "test": f"{DIRECTION_DIR}/results/raw_spline_nn_test_{name}.npz",
            "plots": f"{DIRECTION_DIR}/done/raw_spline_nn_{name}"}[kind]


# NN inputs of the final theta correction (README): cluster inputs, and position in the cell and energy fraction of
# each layer; for phi, the defaults of the script
DIRECTION_THETA_FEATURES = (["nu_sincos", "logE", "r_cl", "theta_cl"] + [f"nu_sincos_L{i}" for i in range(1, 11)]
                            + [f"efrac_L{i}" for i in range(1, 11)])

for _target in ["theta", "phi"]:

    rule:
        # spline and NN corrections of the S-curve of the cluster theta (or phi), trained on the training sample and
        # evaluated on the evaluation sample (s-shape-correction-2d.py): models, angular resolution vs energy
        name:
            f"direction_correction_{_target}"
        input:
            samples=lambda wc: direction_scurve_samples(DIRECTION_EVALUATION_ENERGIES),
            script=DIRECTION_SCRIPTS / "s-shape-correction-2d.py",
        output:
            onnx=direction_correction(_target, "onnx"),
            pt=direction_correction(_target, "pt"),
            splines=direction_correction(_target, "splines"),
            results=direction_correction(_target, "results"),
            test=direction_correction(_target, "test"),
        log:
            f"{DIRECTION_DIR}/logs/correction_{_target}.log",
        threads: DIRECTION_THREADS
        resources:
            mem_mb=direction_mem,
            gpu=1,
        params:
            settings=lambda wc, target=_target: direction_settings(
                "s-shape-correction-2d.py", "correction" if target == "theta" else "correction_phi",
                dict(correctionTarget=target, runTag=DIRECTION_RUN_TAG, doTraining=True, loadModels=False,
                     trainNN=True, exportModels=True, doEvaluation=True, showTrainingProgress=False,
                     **(dict(nn_features=DIRECTION_THETA_FEATURES) if target == "theta" else {}))),
        shell:
            direction_shell("s-shape-correction-2d.py")

    rule:
        # raw / 2D spline / NN comparison in the ALLEGRO style (plot_raw_spline_nn.py) on the test residuals of the
        # correction: residual distributions and mean residual vs nu in the 11 GeV bins of 0-110 GeV, and in 180-200 GeV
        # with high_energy (bins with less than 500 clusters are skipped), in
        # plots/allegro_style/comparison_raw_spline_nn_<config>[_phi][_<run_tag>]_E_<emin>-<emax>_{residual,profile}.pdf
        name:
            f"direction_raw_spline_nn_{_target}"
        input:
            test=direction_correction(_target, "test"),
            script=DIRECTION_SCRIPTS / "plot_raw_spline_nn.py",
        output:
            touch(direction_correction(_target, "plots")),
        log:
            f"{DIRECTION_DIR}/logs/raw_spline_nn_{_target}.log",
        params:
            label=DIRECTION_LABELS[DIRECTION_DETECTOR],
            stem=lambda wc, target=_target: "comparison_raw_spline_nn_"
            + os.path.basename(direction_correction(target, "test"))[len("raw_spline_nn_test_"):-len(".npz")],
            high=" 180-200" if DIRECTION_HIGH_ENERGY else "",
        shell:
            "LOG=$(realpath -m {log}); NPZ=$(realpath {input.test}); cd " + DIRECTION_DIR + " && ("
            + DIRECTION_RUN + " {input.script:q} --all --npz $NPZ --label {params.label:q} -o {params.stem}"
            " --outdir plots/allegro_style"
            " && for bin in{params.high}; do " + DIRECTION_RUN + " {input.script:q} --npz $NPZ --label {params.label:q}"
            " --emin ${{bin%-*}} --emax ${{bin#*-}} -o {params.stem} --outdir plots/allegro_style; done) &> $LOG"


# ------------------------------------------------------------------------------------------------------------------
# regression of the direction

DIRECTION_DATA = f"{DIRECTION_DIR}/data/direction/{DIRECTION_DETECTOR}"


def direction_data_samples(wc):
    """Samples read by direction-data.py for a dataset (sample + cell tag)"""
    sample, cells = wc.dname.replace("_clustercells", ""), "cluster" if wc.dname.endswith("_clustercells") else "all"
    if sample != "origin":
        return [f for folder in DIRECTION_DATA_FOLDERS[sample] for f in direction_samples(folder, [DIRECTION_PRODUCTION_FILE])]
    # origin: the evaluation sample at fixed energies, with all the cells or the cells of the clusters (the same files)
    names = [n for n in direction_folder(DIRECTION_ALLCELLS_FOLDER)
             if re.fullmatch(r"reconstruction_energy_\d+_thetaMinMax_40\.0_140\.0_particle_gamma\.root", n)]
    if not names:
        raise ValueError(f"direction: samples: {DIRECTION_ALLCELLS_FOLDER}: no photons at fixed energy with theta 40-140")
    return direction_samples(DIRECTION_ALLCELLS_FOLDER if cells == "all" else DIRECTION_EVALUATION_FOLDER, names)


rule direction_data:
    # cells of the leading cluster or all the cells of the ECAL barrel around it, layer barycentres and truth of the
    # events of a sample (direction-data.py)
    input:
        samples=direction_data_samples,
        script=DIRECTION_SCRIPTS / "direction-data.py",
    output:
        f"{DIRECTION_DATA}_{{dname}}.npz",
    wildcard_constraints:
        dname=r"(surface|mix|origin)(_clustercells)?",
    log:
        f"{DIRECTION_DIR}/logs/data_{{dname}}.log",
    threads: 1
    resources:
        mem_mb=direction_mem,
    params:
        settings=lambda wc: direction_settings("direction-data.py", "data", dict(
            sample=wc.dname.replace("_clustercells", ""),
            cellSource="cluster" if wc.dname.endswith("_clustercells") else "all")),
    shell:
        direction_shell("direction-data.py")


rule direction_features:
    # inputs of the MLP (per-layer features and line fit) of a dataset, also read by the transformer
    # (direction-mlp.py with featuresOnly)
    input:
        data=lambda wc: f"{DIRECTION_DATA}_{wc.fname.split('_layers')[0]}.npz",
        script=DIRECTION_SCRIPTS / "direction-mlp.py",
    output:
        f"{DIRECTION_DATA}_{{fname}}.npz",
    wildcard_constraints:
        fname=r"(surface|mix)(_clustercells)?_layers(_nu)?",
    log:
        f"{DIRECTION_DIR}/logs/features_{{fname}}.log",
    threads: DIRECTION_THREADS
    resources:
        mem_mb=direction_mem,
    params:
        settings=lambda wc: direction_settings("direction-mlp.py", "features", dict(
            sample=wc.fname.split("_")[0], cellTag="_clustercells" if "_clustercells" in wc.fname else "",
            layerNu=wc.fname.endswith("_nu"), featuresOnly=True)),
    shell:
        direction_shell("direction-mlp.py")


rule direction_cells:
    # cells of the transformer (the nCells most energetic ones) of a dataset (direction-transformer.py with cellsOnly)
    input:
        data=lambda wc: f"{DIRECTION_DATA}_{wc.dsample}.npz",
        script=DIRECTION_SCRIPTS / "direction-transformer.py",
    output:
        f"{DIRECTION_DATA}_{{dsample}}_cells{{ncells}}.npz",
    wildcard_constraints:
        dsample=r"surface|mix",
        ncells=r"\d+",
    log:
        f"{DIRECTION_DIR}/logs/cells_{{dsample}}_{{ncells}}.log",
    threads: DIRECTION_THREADS
    resources:
        mem_mb=direction_mem,
    params:
        settings=lambda wc: direction_settings("direction-transformer.py", "cells", dict(
            sample=wc.dsample, nCells=int(wc.ncells), cellsOnly=True)),
    shell:
        direction_shell("direction-transformer.py")


def direction_mlp_model(name):
    return f"{DIRECTION_DIR}/models/direction_mlp_{DIRECTION_DETECTOR}_{name}.pt"


def direction_transformer_model(name):
    return f"{DIRECTION_DIR}/models/direction_transformer_{DIRECTION_DETECTOR}_{name}.pt"


def _features(s, cellTag=""):
    return f"{DIRECTION_DATA}_{s['sample']}{cellTag}_layers{'_nu' if s['layerNu'] else ''}.npz"


rule direction_mlp:
    # MLP correcting the line fit of the layer barycentres (direction-mlp.py), one run of direction: mlp
    input:
        data=lambda wc: f"{DIRECTION_DATA}_{DIRECTION_MLP[wc.name][1]['sample']}{DIRECTION_MLP[wc.name][1]['cellTag']}.npz",
        features=lambda wc: _features(DIRECTION_MLP[wc.name][1], DIRECTION_MLP[wc.name][1]["cellTag"]),
        script=DIRECTION_SCRIPTS / "direction-mlp.py",
    output:
        model=direction_mlp_model("{name}"),
        results=f"{DIRECTION_DIR}/results/direction_mlp_{DIRECTION_DETECTOR}_{{name}}.txt",
    wildcard_constraints:
        name=_alternatives(DIRECTION_MLP),
    log:
        f"{DIRECTION_DIR}/logs/mlp_{{name}}.log",
    threads: DIRECTION_THREADS
    resources:
        mem_mb=direction_mem,
        gpu=1,
    params:
        settings=lambda wc: direction_settings("direction-mlp.py", "mlp", DIRECTION_MLP[wc.name][1]),
    shell:
        direction_shell("direction-mlp.py")


rule direction_transformer:
    # transformer on the cells (direction-transformer.py), one run of direction: transformer; needs a GPU
    input:
        data=lambda wc: f"{DIRECTION_DATA}_{DIRECTION_TRANSFORMER[wc.name][1]['sample']}.npz",
        features=lambda wc: _features(DIRECTION_TRANSFORMER[wc.name][1]),
        cells=lambda wc: f"{DIRECTION_DATA}_{DIRECTION_TRANSFORMER[wc.name][1]['sample']}_cells"
                         f"{DIRECTION_TRANSFORMER[wc.name][1]['nCells']}.npz",
        script=DIRECTION_SCRIPTS / "direction-transformer.py",
    output:
        model=direction_transformer_model("{name}"),
        results=f"{DIRECTION_DIR}/results/direction_transformer_{DIRECTION_DETECTOR}_{{name}}.txt",
    wildcard_constraints:
        name=_alternatives(DIRECTION_TRANSFORMER),
    log:
        f"{DIRECTION_DIR}/logs/transformer_{{name}}.log",
    threads: DIRECTION_THREADS
    resources:
        mem_mb=direction_mem,
        gpu=1,
    params:
        settings=lambda wc: direction_settings("direction-transformer.py", "transformer", DIRECTION_TRANSFORMER[wc.name][1]),
    shell:
        direction_shell("direction-transformer.py")


DIRECTION_ORIGIN = f"{DIRECTION_DIR}/results/direction_origin_{DIRECTION_DETECTOR}.txt"


rule direction_origin_test:
    # all the models (and the line fits) on the evaluation sample, whose photons come from the origin
    # (direction-origin-test.py): resolution and bias of theta, phi, z0, d0 vs energy
    input:
        data=[f"{DIRECTION_DATA}_origin.npz", f"{DIRECTION_DATA}_origin_clustercells.npz"],
        mlp=[direction_mlp_model(n) for n in DIRECTION_MLP],
        transformer=[direction_transformer_model(n) for n in DIRECTION_TRANSFORMER],
        script=DIRECTION_SCRIPTS / "direction-origin-test.py",
    output:
        DIRECTION_ORIGIN,
    log:
        f"{DIRECTION_DIR}/logs/origin_test.log",
    threads: DIRECTION_THREADS
    resources:
        mem_mb=direction_mem,
        gpu=1,
    params:
        # the models of the workflow, with the cells they use (paths relative to <outdir>/direction)
        settings=lambda wc: direction_settings("direction-origin-test.py", "origin_test", dict(
            models={label: (os.path.relpath(direction_mlp_model(n), DIRECTION_DIR),
                            "cluster" if s["cellTag"] else "all") for n, (label, s) in DIRECTION_MLP.items()},
            transformers={label: (os.path.relpath(direction_transformer_model(n), DIRECTION_DIR), "all")
                          for n, (label, s) in DIRECTION_TRANSFORMER.items()})),
    shell:
        direction_shell("direction-origin-test.py")


rule direction_summary_plots:
    # resolution vs energy of the approaches of the origin test (direction: settings: summary_plots: approaches,
    # by default the labels of the default runs), with that of the S-curve corrections as reference
    input:
        origin=DIRECTION_ORIGIN,
        references=[direction_correction(t, "results") for t in ["theta", "phi"]],
        script=DIRECTION_SCRIPTS / "direction-summary-plots.py",
    output:
        f"{DIRECTION_DIR}/plots/{DIRECTION_DETECTOR}/direction/summary_all.pdf",
    log:
        f"{DIRECTION_DIR}/logs/summary_plots.log",
    threads: 1
    params:
        settings=lambda wc: direction_settings("direction-summary-plots.py", "summary_plots", dict(
            referenceFiles={t: os.path.relpath(direction_correction(t, "results"), DIRECTION_DIR)
                            for t in ["theta", "phi"]})),
    shell:
        direction_shell("direction-summary-plots.py")


# ------------------------------------------------------------------------------------------------------------------
# studies of the README (plots and tables in <outdir>/direction/plots and results); the output of the rule is the
# file <outdir>/direction/done/<study>, written when the script has finished


def _variants(variants):
    """Variants of the position window (label, folder) whose folder is configured in direction: samples"""
    return [(label, folder) for label, folder in variants if folder in DIRECTION_FOLDERS]


DIRECTION_WINDOW_VARIANTS = [("standard", "clusters_for_angle"), ("re-centred", "clusters_for_angle_recentered"),
                             ("re-centred theta", "clusters_for_angle_recentered_theta")]


def _first_transformer():
    return next(iter(DIRECTION_TRANSFORMER.values()), (None, DIRECTION_TRANSFORMER_DEFAULTS))[1]


# {study: (script, settings, inputs)}; settings and inputs are functions, evaluated only for the studies to run
DIRECTION_STUDIES = {
    # S-curve of each layer, on the training sample (sample: evaluation for the evaluation sample)
    "scurve_layers": ("s-shape-layers.py", lambda: dict(sample="training"), lambda: direction_scurve_samples()),
    # decomposition of the S-curve of the cluster in those of the layers
    "scurve_decomposition": ("s-shape-decomposition.py", lambda: dict(sample="evaluation"),
                             lambda: direction_scurve_samples()),
    # cells of the clusters: position windows, re-centring, all-cells barycentre (cache read by position_windows)
    "scurve_cells": ("s-shape-cells.py", lambda: dict(sample="evaluation"), lambda: direction_scurve_samples()),
    "position_windows": ("position-window-study.py", lambda: dict(sample="evaluation"),
                         lambda: direction_scurve_samples() + [f"{DIRECTION_DIR}/done/scurve_cells"]),
    # S-curve and resolution of the variants of the position window that are configured
    "recentring": ("s-shape-recentring.py", lambda: dict(samples=_variants(DIRECTION_WINDOW_VARIANTS)),
                   lambda: [f for _, folder in _variants(DIRECTION_WINDOW_VARIANTS) for f in direction_samples(folder)]),
    # phi bias of each layer, phi resolution and bias of the variants, pointing from the layers
    "phi_layers": ("phi-layers.py", lambda: dict(configs={DIRECTION_DETECTOR: DIRECTION_LABELS[DIRECTION_DETECTOR]},
                                                  sampleDir=DIRECTION_EVALUATION_FOLDER),
                   lambda: direction_samples(DIRECTION_EVALUATION_FOLDER)),
    "phi_resolution": ("phi-resolution.py", lambda: dict(
        configs={DIRECTION_DETECTOR: DIRECTION_LABELS[DIRECTION_DETECTOR]},
        samples=_variants([DIRECTION_WINDOW_VARIANTS[0], DIRECTION_WINDOW_VARIANTS[2]])),
        lambda: [f for _, folder in _variants([DIRECTION_WINDOW_VARIANTS[0], DIRECTION_WINDOW_VARIANTS[2]])
                 for f in direction_samples(folder)]),
    "pointing": ("pointing.py", lambda: dict(configs={DIRECTION_DETECTOR: DIRECTION_LABELS[DIRECTION_DETECTOR]},
                                             sampleDir=DIRECTION_EVALUATION_FOLDER,
                                             layerScurveFile=os.path.relpath(DIRECTION_LAYER_FIT, DIRECTION_DIR)),
                 lambda: direction_samples(DIRECTION_EVALUATION_FOLDER) + [DIRECTION_LAYER_FIT]),
    # attention of the first transformer of direction: transformer
    "attention": ("direction-attention.py", lambda: dict(sample=_first_transformer()["sample"],
                                                         runTag=_first_transformer()["runTag"]),
                  lambda: [direction_transformer_model(f"{_first_transformer()['sample']}{_first_transformer()['runTag']}"),
                           f"{DIRECTION_DATA}_{_first_transformer()['sample']}.npz",
                           _features(dict(_first_transformer(), layerNu=False)),
                           f"{DIRECTION_DATA}_{_first_transformer()['sample']}_cells384.npz"]),
}


# caches written by the studies (relative to <outdir>/direction): per-energy results of s-shape-cells.py (also read by
# position-window-study.py and by s-shape-decomposition.py with clusterPosition allcells)
DIRECTION_STUDY_CACHES = {
    "scurve_cells": lambda: ["results/cells_{}_{}{}".format(
        DIRECTION_DETECTOR, (DIRECTION_SETTINGS.get("scurve_cells") or {}).get("sample", "evaluation"),
        _tag((DIRECTION_SETTINGS.get("scurve_cells") or {}).get("sampleTag", DIRECTION_SAMPLE_TAG)))],
}


rule direction_study:
    input:
        samples=lambda wc: DIRECTION_STUDIES[wc.study][2](),
        script=lambda wc: DIRECTION_SCRIPTS / DIRECTION_STUDIES[wc.study][0],
    output:
        f"{DIRECTION_DIR}/done/{{study}}",
    wildcard_constraints:
        study=_alternatives(DIRECTION_STUDIES),
    log:
        f"{DIRECTION_DIR}/logs/study_{{study}}.log",
    threads: DIRECTION_THREADS
    resources:
        mem_mb=direction_mem,
        gpu=lambda wc: int(wc.study == "attention"),
    params:
        script=lambda wc: DIRECTION_SCRIPTS / DIRECTION_STUDIES[wc.study][0],
        settings=lambda wc: direction_settings(DIRECTION_STUDIES[wc.study][0], wc.study, DIRECTION_STUDIES[wc.study][1]()),
        # caches of the script, removed so that they are made again from the current samples
        caches=lambda wc: " ".join(DIRECTION_STUDY_CACHES.get(wc.study, lambda: [])()) or "none",
    shell:
        "LOG=$(realpath -m {log}); DONE=$(realpath -m {output}); cd " + DIRECTION_DIR + " && mkdir -p models results plots data "
        "&& rm -rf {params.caches} && OMP_NUM_THREADS={threads} "
        + DIRECTION_RUN + " {params.script} --samples-dir " + os.path.abspath(DIRECTION_SAMPLES_DIR)
        + " {params.settings} &> $LOG && touch $DONE"


def direction_targets():
    """Files of the steps listed in direction: targets"""
    steps = {
        "layer_fit": lambda: [DIRECTION_LAYER_FIT],
        "correction": lambda: [direction_correction("theta", k) for k in ("onnx", "results", "plots")],
        "correction_phi": lambda: [direction_correction("phi", k) for k in ("onnx", "results", "plots")],
        "mlp": lambda: [direction_mlp_model(n) for n in DIRECTION_MLP],
        "transformer": lambda: [direction_transformer_model(n) for n in DIRECTION_TRANSFORMER],
        "origin_test": lambda: [DIRECTION_ORIGIN],
        "summary_plots": lambda: rules.direction_summary_plots.output,
        "studies": lambda: [f"{DIRECTION_DIR}/done/{s}" for s in DIRECTION_STUDIES],
    }
    steps.update({s: (lambda s=s: [f"{DIRECTION_DIR}/done/{s}"]) for s in DIRECTION_STUDIES})
    targets = []
    for step in DIRECTION_CFG.get("targets") or []:
        if step not in steps:
            raise ValueError(f"direction: targets: unknown step {step} (the steps are {', '.join(steps)})")
        targets += list(steps[step]())
    if targets and not os.path.exists(DIRECTION_PYTHON):
        raise ValueError(f"direction: {DIRECTION_PYTHON} not found: create the virtual environment with "
                         f"'cd {DIRECTION_SCRIPTS} && source setup.sh', or give its Python with direction: python")
    return targets
