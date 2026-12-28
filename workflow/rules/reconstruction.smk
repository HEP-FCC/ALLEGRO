# reconstruction.smk
# reconstruction with the official ALLEGRO reconstruction of FCC-config (run_digi_reco.py), copied for
# each sample so that the calibration constants can be changed without modifying FCC-config: with those
# computed by the calibration chain (calibration: use:) and/or given in the configuration (constants)
#
# Produces <outdir>/<sample>/reco/<point>/chunk<n>.root, each reconstructing a block of events of the
# merged simulation <outdir>/<sim sample>/sim/<point>.root; the blocks are then merged by merge.smk.


def reco_constants(name):
    """Constants of run_digi_reco_common.py to change for a sample: global ones (reco: constants:)
    updated by those of the sample (reco_constants:)"""
    constants = dict(RECO_CFG.get("constants", {}))
    constants.update(sample_cfg(name).get("reco_constants", {}))
    return constants


def reco_data_folder(name):
    """Folder with the neighbour and noise maps (--dataFolder of the reconstruction)"""
    folder = sample_cfg(name).get("data_folder", RECO_CFG.get("data_folder"))
    if not folder and RECO_CFG.get("maps"):
        # the maps made by the workflow
        return os.path.abspath(DATA_DIR) + "/"
    if not folder:
        raise ValueError(f"sample {name}: data_folder (neighbour and noise maps) is not set")
    # relative paths are relative to the output directory (as <runname>/data for runParallel.py)
    return os.path.abspath(os.path.join(OUTDIR, folder)) + "/"


def reco_maps(wc):
    """Neighbour and noise maps read by a reconstruction job, if they are made by the workflow (reco: maps: true,
    see maps.smk): the reconstruction then waits for them, and is run again when they change. Otherwise, and for
    the samples with another data folder, the folder is used as it is, and must have been filled before."""
    if RECO_CFG.get("maps") and reco_data_folder(wc.sample) == os.path.abspath(DATA_DIR) + "/":
        return NEIGHBOUR_FILES + NOISE_FILES
    return []


def reco_calibration(wc):
    """Results of the calibration chain used in the reconstruction (calibration: use:, as useUpdatedCalibrations
    of runParallel.py): sampling fractions and/or upstream and downstream corrections of the ECAL barrel"""
    inputs = {}
    if "sampling" in CALIB_USE:
        inputs["sf"] = SF_JSON
    if "upstream" in CALIB_USE:
        inputs["corrections"] = CORRECTIONS_JSON
    return inputs


rule reco_scripts:
    # Copy the reconstruction scripts of FCC-config into the output directory of the sample, changing
    # the constants of the sample. One job per sample (the only wildcard is {sample}).
    # Named outputs (steering=..., common=...) can be used as {output.steering} in the command and
    # referred to from other rules as rules.reco_scripts.output.steering (see the reconstruct rule).
    # unpack() turns the dictionary returned by an input function into named inputs (here sf and corrections,
    # when they are used: the scripts are then made after the calibration, and again when it changes).
    input:
        unpack(reco_calibration),
        # with ecal_barrel_replacement, the compact file of the detector read by the reconstruction
        detector=DETECTOR_INPUT,
    output:
        steering=f"{OUTDIR}/{{sample}}/reco_scripts/ALLEGRO_{DETECTOR_VERSION}/run_digi_reco.py",
        common=f"{OUTDIR}/{{sample}}/reco_scripts/ALLEGRO_common/run_digi_reco_common.py",
    log:
        f"{OUTDIR}/{{sample}}/logs/reco_scripts.log",
    params:
        constants=lambda wc: shlex.quote(json.dumps(reco_constants(wc.sample))),
        outdir=lambda wc: f"{OUTDIR}/{wc.sample}/reco_scripts",
        # a params function can also take the inputs of the job: the files themselves are read by the script,
        # since they do not exist yet when the parameters are computed
        calibration=lambda wc, input: " ".join(
            f"--{option} {input[name]}" for name, option in [("sf", "sampling-fractions"), ("corrections", "corrections")]
            if name in input.keys())
        # with ecal_barrel_replacement, the detector read by the reconstruction (in this parameter, so that the
        # command of the rule, and so the existing productions, do not change)
        + (f" --detector {os.path.abspath(DETECTOR_COMPACT)}" if DETECTOR_COMPACT else "")
        # reco: fccconfig: the scripts of another FCC-config (its FCCee folder) instead of that of env.sh, e.g. a branch
        # not yet in the stack
        + (f" --fccconfig {os.path.abspath(os.path.expanduser(RECO_CFG['fccconfig']))}" if RECO_CFG.get("fccconfig") else ""),
    shell:
        "python {WORKFLOW_DIR}/scripts/prepare_reco_scripts.py --version {DETECTOR_VERSION} --outdir {params.outdir} "
        "{params.calibration} --constants {params.constants} &> {log}"


def reco_args(wc):
    """Arguments of run_digi_reco.py for a job: block of events, data folder, global and sample options"""
    s = sample_cfg(wc.sample)
    c = reco_table(wc.sample)[wc.point][int(wc.chunk)]
    args = f"--IOSvc.FirstEventEntry {c['first']} -n {c['nevt']} --dataFolder {reco_data_folder(wc.sample)}"
    return args + " " + RECO_CFG.get("args", "") + " " + s.get("reco_args", "")


def reco_input(wc):
    """Simulation file read by a reconstruction job: the merged simulation of the point, or the simulation file
    of the corresponding job if the simulation is not merged (merge_sim: false)"""
    sim = sim_sample(wc.sample)
    if merges_sim(sim):
        return f"{OUTDIR}/{sim}/sim/{wc.point}.root"
    return f"{OUTDIR}/{sim}/sim/{wc.point}/chunk{wc.chunk}.root"


rule reconstruct:
    input:
        # the merged simulation of the point: of this sample, or of the sample given by sim_from
        sim=reco_input,
        # the scripts of this sample; rules.<rule>.output.<name> is the output pattern of another rule,
        # here with the {sample} wildcard, which Snakemake fills with the sample of this job
        steering=rules.reco_scripts.output.steering,
        common=rules.reco_scripts.output.common,
        # the neighbour and noise maps, if they are made by the workflow
        maps=reco_maps,
        # the models and other files needed by the options of the reconstruction (data_files.smk, included after this
        # file: hence the lambda, which calls the function only when the jobs are created)
        data_files=lambda wc: reco_data_files(wc),
    output:
        chunk_output("reco", f"{OUTDIR}/{{sample}}/reco/{{point}}/chunk{{chunk}}.root"),
    log:
        f"{OUTDIR}/{{sample}}/logs/reco/{{point}}/chunk{{chunk}}.log",
    benchmark:
        f"{OUTDIR}/{{sample}}/benchmarks/reco/{{point}}/chunk{{chunk}}.tsv"
    # no "threads:": the reconstruction is single-threaded (default: 1 core per job)
    resources:
        mem_mb=lambda wc: int(sample_cfg(wc.sample).get("reco_mem_mb", 4000)),
    # among the jobs ready to run, Snakemake starts first those with higher priority (default 0): the reconstruction
    # of a simulated block starts before new simulation jobs, so that the temporary simulation files are deleted soon
    priority: 1
    params:
        # a function given directly (without lambda) is called with the wildcards
        args=reco_args,
    shell:
        "k4run {input.steering} --IOSvc.Input {input.sim} --IOSvc.Output {output} {params.args} &> {log}"
