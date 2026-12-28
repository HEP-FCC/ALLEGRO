# common.smk
# configuration, software environment and expansion of the samples in points and jobs (chunks)
#
# This file contains no rules: only Python code (variables and functions) used by the rules of the other
# files. Snakemake runs it when the Snakefile is read, before building the graph of jobs.
#
# Vocabulary used in the whole workflow:
# - sample: an entry of "samples" in the configuration, e.g. "zqq" or "clusters"
# - point:  one set of generator parameters of a sample, e.g. "gamma_E10000_th90" (photons of 10 GeV at
#           90 degrees) or "p8_ee_Zud_ecm91" (a Pythia8 or Whizard process); a sample with several energies has
#           several points
# - chunk:  one job of a point; the events of a point are split in chunks of events_per_job events
#
# Output files: <outdir>/<sample>/{gen,sim,reco}/<point>/chunk<n>.{hepmc3,stdhep,root} for the single jobs,
#               <outdir>/<sample>/{sim,reco}/<point>.root for the merged files
#
# The calibration chain (geometry.smk, maps.smk, calibration.smk) writes in <outdir>/geometry, in the data folder
# (<outdir>/data) and in <outdir>/sampling, <outdir>/upstream and <outdir>/sampling_vs_{energy,theta}. The last
# ones are also samples, called calibration samples below: electrons simulated in the ECAL barrel alone, defined
# in the "calibration" section of the configuration instead of "samples", and split in points and chunks as the
# other samples.

import functools
import json
import math
import os
import shlex
import zlib
from pathlib import Path

# "workflow" is an object provided by Snakemake; workflow.basedir is the directory of the Snakefile
WORKFLOW_DIR = Path(workflow.basedir)
ALLEGRO_DIR = WORKFLOW_DIR.parent
# "config" is the dict filled from the configuration files (see configfile in the Snakefile).
# Directory with env.sh and the local packages (FCCBASEDIR): by default the parent of the ALLEGRO repository
BASEDIR = Path(config.get("basedir") or ALLEGRO_DIR.parent).resolve()
OUTDIR = config.get("outdir", "results")
# Directory for the (large) simulation files, e.g. on another disk: <outdir>/<sample>/sim is then a symbolic link
# to <sim_outdir>/<sample>/sim (created in all_targets), so that the rules do not depend on where the files are
SIM_OUTDIR = config.get("sim_outdir")
DETECTOR = config.get("detector", "FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml")
RECO_CFG = config.get("reco", {})
DETECTOR_VERSION = RECO_CFG.get("detector_version", "o1_v03")
# directory (relative to $K4GEO) and name of the compact file of the full detector
DETECTOR_DIR = os.path.dirname(DETECTOR)
DETECTOR_NAME = Path(DETECTOR).stem

# Calibration chain: "or {}" because an empty section of a YAML file is read as None
CALIB_CFG = config.get("calibration") or {}
# compact file of the ECAL barrel included by the compact file of the full detector (without .xml), relative to the
# directory of the latter, e.g. ../ALLEGRO_o1_v03/ECalBarrel_thetamodulemerged for ALLEGRO_o2_v01, which includes the
# ECAL barrel of ALLEGRO_o1_v03. Snakemake cannot read the include itself: $K4GEO is known only inside the jobs.
# The calibration samples (ECAL barrel alone) are simulated with the DectEmptyMaster.xml of its directory.
ECAL_BARREL_XML = CALIB_CFG.get("ecal_barrel_xml", "ECalBarrel_thetamodulemerged")
# its directory, relative to $K4GEO (that of the detector for a name without directory)
ECAL_BARREL_DIR = os.path.normpath(os.path.join(DETECTOR_DIR, os.path.dirname(ECAL_BARREL_XML)))
ECAL_BARREL_INCLUDED = f"$K4GEO/{ECAL_BARREL_DIR}/{Path(ECAL_BARREL_XML).name}.xml"
# Another ECAL barrel in place of that of the detector (ecal_barrel_replacement: its compact file, absolute or relative
# to the directory where the workflow runs), e.g. with another absorber or active material: the rule detector_compact
# (geometry.smk) writes in <outdir>/geometry/compact a copy of the compact file of the detector with this ECAL barrel,
# a copy of the latter and a link to the DectDimensions.xml of the directory of the replaced ECAL barrel (read by
# write_calibration_xml.py); the steps that load the full detector or the ECAL barrel use these files.
ECAL_BARREL_REPLACEMENT = config.get("ecal_barrel_replacement")
if ECAL_BARREL_REPLACEMENT:
    ECAL_BARREL_REPLACEMENT = os.path.abspath(ECAL_BARREL_REPLACEMENT)
    if not ECAL_BARREL_REPLACEMENT.endswith(".xml") or not os.path.isfile(ECAL_BARREL_REPLACEMENT):
        raise ValueError(f"ecal_barrel_replacement: {ECAL_BARREL_REPLACEMENT} is not an existing .xml file")
# name (without .xml) of the ECAL barrel in the names of the derived files (e.g. <name>_calibration.xml)
ECAL_BARREL_NAME = Path(ECAL_BARREL_REPLACEMENT).stem if ECAL_BARREL_REPLACEMENT else Path(ECAL_BARREL_XML).name
DETECTOR_K4GEO = DETECTOR
COMPACT_DIR = f"{OUTDIR}/geometry/compact"
DETECTOR_COMPACT = f"{COMPACT_DIR}/{DETECTOR_NAME}.xml" if ECAL_BARREL_REPLACEMENT else None
# the files made by detector_compact, inputs of the jobs that read them (none without replacement)
DETECTOR_INPUT = ([DETECTOR_COMPACT, f"{COMPACT_DIR}/{ECAL_BARREL_NAME}.xml", f"{COMPACT_DIR}/DectDimensions.xml"]
                  if ECAL_BARREL_REPLACEMENT else [])
# The commands of the rules read the compact file of the detector as $K4GEO/{DETECTOR} (or {DETECTOR} for the scripts
# that prepend $K4GEO), and those of the ECAL barrel as $K4GEO/{DETECTOR_DIR}/DectEmptyMaster.xml and
# $K4GEO/{DETECTOR_DIR}/{ECAL_BARREL_XML}.xml. Snakemake runs a job again when the text of its command in the rule
# changes: so that the existing productions are not made again, these commands are unchanged, and the variables are
# set here for the directory of the ECAL barrel and for the files of detector_compact (paths relative to $K4GEO,
# computed in the job).
DETECTOR_DIR = ECAL_BARREL_DIR
ECAL_BARREL_XML = Path(ECAL_BARREL_XML).name
if ECAL_BARREL_REPLACEMENT:
    DETECTOR = f"$(realpath -m --relative-to=$K4GEO {os.path.abspath(DETECTOR_COMPACT)})"
    ECAL_BARREL_XML = (f"$(realpath -m --relative-to=$K4GEO/{DETECTOR_DIR} "
                       f"{os.path.abspath(COMPACT_DIR)}/{ECAL_BARREL_NAME})")
# results of the calibration chain used by the following steps instead of the constants of the scripts
CALIB_USE = set(CALIB_CFG.get("use") or [])
# samples of the calibration chain, and compact file of the ECAL barrel with which each of them is simulated
# (produced by the rule calibration_xml of geometry.smk): the sampling fractions, those at several energies and at
# several angles (to check that they do not depend on them), and the upstream and downstream corrections
CALIB_XML = {
    "sampling": f"{OUTDIR}/geometry/xml/{ECAL_BARREL_NAME}_calibration.xml",
    "sampling_vs_energy": f"{OUTDIR}/geometry/xml/{ECAL_BARREL_NAME}_calibration.xml",
    "sampling_vs_theta": f"{OUTDIR}/geometry/xml/{ECAL_BARREL_NAME}_calibration.xml",
    "upstream": f"{OUTDIR}/geometry/xml/{ECAL_BARREL_NAME}_upstream.xml",
}
# calibration samples whose sampling fractions are computed (rules sampling_histograms and merge_calibration)
SAMPLING_SAMPLES = ["sampling", "sampling_vs_energy", "sampling_vs_theta"]
# steps whose results can be used by the following ones (calibration: use:)
CALIB_USE_STEPS = ["sampling", "upstream"]
# folder of the neighbour and noise maps (--dataFolder of the reconstruction)
DATA_DIR = os.path.normpath(os.path.join(OUTDIR, RECO_CFG.get("data_folder") or "data"))

# the names of these directories of the output directory cannot be used for the samples
RESERVED_NAMES = set(CALIB_XML) | {"geometry", "mva", "photonid", Path(os.path.relpath(DATA_DIR, OUTDIR)).parts[0]}
for _name in config.get("samples") or {}:
    if _name in RESERVED_NAMES:
        raise ValueError(f"sample {_name}: this name is used by the calibration chain, choose another one")
for _step in CALIB_USE - set(CALIB_USE_STEPS):
    raise ValueError(f"calibration: use: unknown step {_step} (the steps are {', '.join(CALIB_USE_STEPS)})")

# Every "shell:" command of the rules is run with bash, and shell.prefix() is prepended to all of them.
# Here the prefix sets up the software stack with env.sh, unless the stack is already set up (e.g. when
# snakemake is run from a Key4hep shell instead of run.sh). env.sh refuses to run if positional
# arguments are set, hence the "set --"; it also changes directory, hence the explicit return to the
# working directory of the job. "set -eo pipefail" makes the job fail at the first failing command.
# ALLEGRO is the repository of the workflow, used by some scripts (e.g. geometry/material_scan.py) to find their
# files: env.sh sets it only if ALLEGRO is in the work area.
shell.executable("/bin/bash")
shell.prefix(
    f'if [ -z "$KEY4HEP_STACK" ]; then set --; JOB_WORKDIR="$PWD"; cd {BASEDIR} && source env.sh {config.get("env_args", "")} > /dev/null 2>&1; cd "$JOB_WORKDIR"; fi; '
    '[ -n "$KEY4HEP_STACK" ] || (echo "ERROR: the setup of the software stack with env.sh failed" >&2; false) || exit 1; '
    f"export ALLEGRO={ALLEGRO_DIR}; set -eo pipefail; "
)

# Regular expressions that the values of the wildcards must match. By default a wildcard matches any
# string (".+"), also containing "/", which can make two rules match the same file (ambiguity). E.g.
# without these constraints "zqq/sim/p8_ee_Zud_ecm91/chunk0.root" could also be read by the merge rule as a merged
# file with point="p8_ee_Zud_ecm91/chunk0".
wildcard_constraints:
    sample=r"[^/]+",
    point=r"[^/]+",
    chunk=r"\d+",
    step=r"sim|reco",


def sample_cfg(name):
    """Configuration of a sample, with the defaults of sample_defaults"""
    if name in CALIB_XML:
        # calibration sample: particle gun, simulation only, without the defaults of the other samples (e.g. the
        # hits to drop) but with the same parameters (particles, energies, events, threads, seed...)
        s = dict(threads=1, events_per_job="auto")
        s.update(CALIB_CFG.get(name) or {})
        s.update(generator="gun", reco=False)
    else:
        s = dict(config.get("sample_defaults", {}))
        s.update(config["samples"][name])
    s["name"] = name
    return s


def as_bool(value):
    """Boolean value of the configuration: --config on the command line gives strings (e.g. merge_calo_contributions=false)"""
    if isinstance(value, str):
        return value.strip().lower() not in ("no", "false", "f", "n", "0", "off", "")
    return bool(value)


def fmt(x):
    return f"{x:g}"


def default_seed(name):
    # different (but reproducible) seeds for different samples; set seed: 0 in the sample to get the
    # same seeds as runParallel.py with initialSeed = 0. They stay below 900000000, the maximum seed of Pythia8,
    # for samples with less than 10000 jobs
    return (zlib.crc32(name.encode()) % 89990) * 10000


# lru_cache: the result is computed once per sample and then reused, since the rules call these
# functions many times (once per job) while the graph is built
@functools.lru_cache(maxsize=None)
def sim_table(name):
    """Points of a sample, each with its list of simulation jobs (chunks).

    Returns a dict {point name: {"point": point parameters, "chunks": [chunk parameters]}}.
    The points and the jobs are ordered as in runParallel.py (particles, then thetas, then energies),
    and the seed of each job is seed + job number (starting from 1)."""
    s = sample_cfg(name)
    gen = s.get("generator", "gun")
    threads = int(s.get("threads", 1))
    nevt = int(s["events"])
    seed = int(s.get("seed", default_seed(name)))
    points = []
    if gen in ("pythia8", "whizard"):
        for proc in s["processes"]:
            points.append(dict(name=proc, process=proc))
    elif gen == "hepmc_file":
        for pname, fname in s["files"].items():
            points.append(dict(name=pname, file=os.path.abspath(fname)))
    elif gen == "multiparticle_gun":
        # one point per gun configuration: keys of the MLPF gun (npart_range, eta_range or costheta_range,
        # mom_range, drmax, pid_list), optionally on top of a configuration file (config)
        for pname, gun in s["guns"].items():
            points.append(dict(name=pname, gun=dict(gun)))
    elif gen in ("gun", "displaced_photons"):
        particles = sorted(set(s.get("particles", ["e-"])))
        # theta_range: null removes a default theta range (e.g. that of calibration: sampling:) to use thetas
        if s.get("theta_range"):
            thetas = [tuple(float(t) for t in s["theta_range"])]
        else:
            thetas = [(float(t), float(t)) for t in sorted(set(s.get("thetas", [90])))]
        if "energy_bins" in s:
            raise ValueError(f"sample {name}: energy_bins was removed (steps in the spectrum): use energy_range, with "
                             "energy_distribution: log for a continuous spectrum uniform in log(p)")
        if "energy_range" in s:
            energies = [None]
        else:
            energies = [(e, e) for e in sorted(set(int(e) for e in s["energies"]))]
        for particle in particles:
            for tmin, tmax in thetas:
                for e in energies:
                    tstr = f"th{fmt(tmin)}" if tmin == tmax else f"th{fmt(tmin)}-{fmt(tmax)}"
                    if e is None:
                        estr = "E{}-{}".format(*s["energy_range"])
                        emin, emax = s["energy_range"]
                    else:
                        estr = f"E{e[0]}"
                        emin, emax = e
                    pname = f"{particle}_{estr}" if gen == "displaced_photons" else f"{particle}_{estr}_{tstr}"
                    points.append(dict(name=pname, particle=particle, emin=emin, emax=emax, tmin=tmin, tmax=tmax))
    else:
        raise ValueError(f"sample {name}: unknown generator {gen}")

    table = {}
    job_id = 1
    for p in points:
        if s.get("events_per_job", "auto") != "auto":
            per_job = int(s["events_per_job"])
        elif gen == "gun" and p["emin"] is not None and p["emin"] == p["emax"]:
            # as in runParallel.py: 210 events at 10 GeV, scaled with energy, times the number of threads
            per_job = int(210 * (10000. / p["emin"])**1.2) * threads
        else:
            per_job = 2000 * threads
        per_job = max(1, min(nevt, per_job))
        chunks = []
        first = 0
        while first < nevt:
            n = min(per_job, nevt - first)
            chunks.append(dict(index=len(chunks), nevt=n, first=first, seed=seed + job_id, emin=p.get("emin"),
                               emax=p.get("emax")))
            first += n
            job_id += 1
        table[p["name"]] = dict(point=p, chunks=chunks, nevt=nevt)
    return table


def gun_from_hepmc(name):
    """Whether the particle gun of a sample is generated as HepMC3 files by utils/generate_particle_gun.py (generation
    step, then ddsim --inputFiles) instead of by ddsim: with energy_distribution: log, momentum uniform in log(p) in
    energy_range, which the gun of ddsim cannot do (uniform in p)"""
    s = sample_cfg(name)
    dist = s.get("energy_distribution", "uniform")
    if dist not in ("uniform", "log"):
        raise ValueError(f"sample {name}: energy_distribution must be uniform or log, not {dist}")
    if dist == "uniform" or s.get("generator", "gun") != "gun":
        return False
    if "energy_range" not in s:
        raise ValueError(f"sample {name}: energy_distribution: log needs energy_range")
    return True


def sim_sample(name):
    """Sample whose simulation is reconstructed by sample name (itself, or the one given by sim_from)"""
    return sample_cfg(name).get("sim_from", name)


def has_sim(name):
    return "sim_from" not in sample_cfg(name)


def has_reco(name):
    return bool(sample_cfg(name).get("reco", False))


def merges_sim(name):
    """Whether the simulation of the jobs of a sample is merged into one file per point (merge_sim, default true).
    With merge_sim: false each reconstruction job reads the simulation file of one job, which is deleted once
    reconstructed (unless keep_chunks includes sim): no merged simulation is kept, e.g. for large training samples"""
    merge = bool(sample_cfg(name).get("merge_sim", True))
    if not merge and not has_reco(name):
        raise ValueError(f"sample {name}: merge_sim: false needs reco: true (the simulation would not be saved)")
    return merge


def merges_reco(name):
    """Whether the reconstruction of the jobs of a sample is merged into one file per point (merge_reco, default
    true). With merge_reco: false the final outputs are the reconstruction files of the single jobs, e.g. as
    inputs for further processing that works on one file per job"""
    return bool(sample_cfg(name).get("merge_reco", True))


@functools.lru_cache(maxsize=None)
def reco_table(name):
    """Reconstruction jobs of each point: blocks of reco_events_per_job events of the merged simulation,
    or one job per simulation job if the simulation is not merged (each job then reads one simulation file)"""
    s = sample_cfg(name)
    per_job = int(s.get("reco_events_per_job", 500))
    table = {}
    for pname, entry in sim_table(sim_sample(name)).items():
        if not merges_sim(sim_sample(name)):
            table[pname] = [dict(index=c["index"], first=0, nevt=c["nevt"]) for c in entry["chunks"]]
            continue
        nevt = entry["nevt"]
        table[pname] = [dict(index=i, first=first, nevt=min(per_job, nevt - first))
                        for i, first in enumerate(range(0, nevt, per_job))]
    return table


# The functions below take "wc" (the wildcards of a job, an object with one attribute per wildcard,
# e.g. wc.sample, wc.point, wc.chunk) and are used by the rules to compute inputs or parameters that
# depend on the job: Snakemake calls them for each job, once the wildcard values are known.

def sim_chunk(wc):
    """Parameters (number of events, seed, energies...) of the simulation job given by the wildcards"""
    return sim_table(wc.sample)[wc.point]["chunks"][int(wc.chunk)]


def chunk_files(step, sample, point):
    """Files of all the jobs of a point, i.e. the inputs of the merge"""
    n = len(sim_table(sample)[point]["chunks"]) if step == "sim" else len(reco_table(sample)[point])
    return [f"{OUTDIR}/{sample}/{step}/{point}/chunk{i}.root" for i in range(n)]


def merged_events(wc):
    """Expected number of events in a merged file"""
    return sim_table(sim_sample(wc.sample))[wc.point]["nevt"]


def chunk_output(step, path):
    # The outputs of the single jobs of a step (gen, sim, reco, or calib for the histograms and the energies of the
    # jobs of the calibration samples) are removed once they have been used, unless keep_chunks is true or a list
    # containing the step (e.g. [reco], to keep the reconstruction files of the single jobs as inputs for further
    # processing, while the merged simulation is enough for the reconstruction).
    # temp() marks an output as temporary: Snakemake deletes it as soon as all the jobs that use it as
    # input have finished, and does not produce it again as long as the files made from it are up to date.
    keep = config.get("keep_chunks", False)
    keep = keep if isinstance(keep, bool) else step in keep
    # the reconstruction files of the single jobs are also the final outputs of the samples with merge_reco: false.
    # temp() applies to all the outputs of a rule, not to those of one sample: they are then kept for all samples
    if step == "reco" and any(not merges_reco(name) for name in config.get("samples") or {}):
        keep = True
    return path if keep else temp(path)


def link_sim_dir(name):
    """Make <outdir>/<sample>/sim a symbolic link to <sim_outdir>/<sample>/sim (if sim_outdir is set)"""
    link = Path(OUTDIR) / name / "sim"
    target = (Path(SIM_OUTDIR) / name / "sim").resolve()
    if link.is_symlink() and link.resolve() == target:
        return
    if link.exists() or link.is_symlink():
        raise ValueError(f"sample {name}: {link} already exists and is not a link to {target}: move its files "
                         f"to {target} and remove it, or remove sim_outdir from the configuration")
    target.mkdir(parents=True, exist_ok=True)
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)


def calibration_targets():
    """Files of the steps of the calibration chain listed in calibration: targets: (the other steps run only if
    their outputs are needed, e.g. the neighbour and noise maps by the reconstruction with reco: maps: true).
    The lists of files are defined with the rules that produce them (geometry.smk, maps.smk, calibration.smk)."""
    steps = {
        "gdml": [GDML_FILE],
        "xml": sorted(set(CALIB_XML.values())),
        "x0": X0_PLOTS,
        "neighbours": NEIGHBOUR_FILES,
        "noise": NOISE_FILES,
        "sampling": lambda: [SF_JSON] + [f"{OUTDIR}/sampling/fractions/{p}/SF.json" for p in calib_points("sampling")],
        "upstream": lambda: [CORRECTIONS_JSON],
        "sampling_vs_energy": lambda: [sampling_study_plots("sampling_vs_energy")],
        "sampling_vs_theta": lambda: [sampling_study_plots("sampling_vs_theta")],
    }
    targets = []
    for step in CALIB_CFG.get("targets") or []:
        if step not in steps:
            raise ValueError(f"calibration: targets: unknown step {step} (the steps are {', '.join(steps)})")
        # the files of the calibration samples are listed only if needed: their parameters may not be set
        targets += steps[step]() if callable(steps[step]) else steps[step]
    return targets


def all_targets():
    """Final files of all the configured samples and of the requested calibration, MVA, photon ID and photon direction
    steps: the inputs of rule all"""
    # mva_targets(), photonid_targets() and direction_targets() are defined in mva.smk, photonid.smk and direction.smk,
    # included after this file (the function is called by rule all)
    targets = calibration_targets() + mva_targets() + photonid_targets() + direction_targets()
    for name in config.get("samples") or {}:
        if SIM_OUTDIR and has_sim(name):
            link_sim_dir(name)
        if has_sim(name) and merges_sim(name):
            targets += [f"{OUTDIR}/{name}/sim/{p}.root" for p in sim_table(name)]
        if has_reco(name):
            if merges_reco(name):
                targets += [f"{OUTDIR}/{name}/reco/{p}.root" for p in reco_table(name)]
            else:
                targets += [f for p in reco_table(name) for f in chunk_files("reco", name, p)]
    return targets
