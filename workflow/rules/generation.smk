# generation.smk
# event generation in HepMC3 format, for the samples that do not use the particle gun of ddsim:
# - pythia8: Pythia8 with a command file of FCC-config ($FCCCONFIG/Generator/Pythia8/<process>.cmd), or another one
# - displaced_photons: ALLEGRO/utils/generate_displaced_photons.py (a different vertex in every event)
#
# Produces <outdir>/<sample>/gen/<point>/chunk<n>.hepmc3, read by the simulation job with the same
# sample/point/chunk (see simulation.smk).

PDG_CODES = {"gamma": 22, "e-": 11, "e+": -11, "mu-": 13, "mu+": -13, "pi0": 111, "pi+": 211, "pi-": -211}


# Compile the small Pythia8 -> HepMC3 program (scripts/pythia8_hepmc.cc) once per output directory.
# This rule has no wildcards: its output is a single file. Since the "generate" jobs of pythia8 samples
# list this file among their inputs, Snakemake runs this rule first (and again only if the .cc changes).
rule build_pythia8_generator:
    input:
        WORKFLOW_DIR / "scripts" / "pythia8_hepmc.cc",
    output:
        f"{OUTDIR}/.bin/pythia8_hepmc",
    # log: file for the output of the command. It is not created by Snakemake: the command writes it
    # (here with "&> {log}"). Snakemake shows its path when a job fails.
    log:
        f"{OUTDIR}/.bin/pythia8_hepmc.log",
    # In the shell command, {input}, {output}, {log}, {params.x}, {wildcards.x}, {threads} are replaced by
    # the values of the job (Python str.format syntax); literal braces would have to be doubled.
    shell:
        "g++ -O2 -std=c++17 {input} -o {output} $(pythia8-config --cxxflags --libs) $(HepMC3-config --cflags --libs) &> {log}"


def pythia8_custom_cmnd(name, process):
    """Command file given for a process in cmnd: of the sample (absolute path), or None for the official one of
    FCC-config"""
    cmnd = (sample_cfg(name).get("cmnd") or {}).get(process)
    return os.path.abspath(cmnd) if cmnd else None


def gen_inputs(wc):
    """Inputs of a generation job: they depend on the generator of the sample (see unpack below)"""
    gen = sample_cfg(wc.sample).get("generator", "gun")
    if gen == "pythia8":
        inputs = dict(exe=f"{OUTDIR}/.bin/pythia8_hepmc")
        # a command file given in the configuration is an input: the events are generated again if it changes.
        # The command files of FCC-config are found only in the job ($FCCCONFIG is set by env.sh), like the geometry
        cmnd = pythia8_custom_cmnd(wc.sample, sim_table(wc.sample)[wc.point]["point"]["process"])
        if cmnd:
            inputs["cmnd"] = cmnd
        return inputs
    if gen == "displaced_photons":
        return dict(exe=ALLEGRO_DIR / "utils" / "generate_displaced_photons.py")
    if gen == "multiparticle_gun":
        inputs = dict(exe=ALLEGRO_DIR / "utils" / "generate_multiparticle_gun.py")
        gun = sim_table(wc.sample)[wc.point]["point"]["gun"]
        if "config" in gun:
            # the configuration file is an input: the events are generated again if it changes
            inputs["config"] = os.path.abspath(gun["config"])
        return inputs
    raise ValueError(f"sample {wc.sample}: generator {gen} does not need a generation step")


def gen_command(wc, input, output):
    """Command of a generation job, with the number of events and the seed of the chunk"""
    s = sample_cfg(wc.sample)
    c = sim_chunk(wc)
    if s["generator"] == "pythia8":
        process = sim_table(wc.sample)[wc.point]["point"]["process"]
        cmnd = input.cmnd if hasattr(input, "cmnd") else f"$FCCCONFIG/Generator/Pythia8/{process}.cmd"
        # the XML data must match the library: PYTHIA8DATA of the stack may point to another version
        return (f"CMND={cmnd}; [ -f \"$CMND\" ] || {{ echo \"ERROR: Pythia8 command file $CMND not found\" >&2; exit 1; }}; "
                f"export PYTHIA8DATA=$(pythia8-config --xmldoc); {input.exe} $CMND {c['nevt']} {c['seed']} {output}")
    p = sim_table(wc.sample)[wc.point]["point"]
    if s["generator"] == "multiparticle_gun":
        # values of the configuration as --set key=value (lists as comma-separated values)
        sets = " ".join(f"--set {k}={','.join(str(x) for x in v) if isinstance(v, list) else v}" for k, v in p["gun"].items() if k != "config")
        config = f"--config {input.config} " if "config" in p["gun"] else ""
        return f"python -u {input.exe} {config}{sets} -n {c['nevt']} -o {output} --seed {c['seed']}"
    return (f"python -u {input.exe} -n {c['nevt']} -o {output} --seed {c['seed']} --pdg {PDG_CODES[p['particle']]} "
            f"--energyMin {c['emin'] / 1000.} --energyMax {c['emax'] / 1000.} {s.get('generator_args', '')}")


rule generate:
    # input: given by a function of the wildcards ("input function"). unpack() is needed because the
    # function returns a dict: its keys become named inputs, usable as {input.exe} and {input.cmnd}.
    input:
        unpack(gen_inputs),
    # output: a pattern with the wildcards {sample}, {point}, {chunk}. In an f-string the braces of the
    # wildcards must be doubled ({{sample}}) so that Python leaves them for Snakemake.
    output:
        chunk_output("gen", f"{OUTDIR}/{{sample}}/gen/{{point}}/chunk{{chunk}}.hepmc3"),
    log:
        f"{OUTDIR}/{{sample}}/logs/gen/{{point}}/chunk{{chunk}}.log",
    # params: extra values for the command that are not files. Snakemake records them, and by default
    # reruns a job if they change (as when its command changes). A param can be a function, called with
    # the arguments it declares (here the wildcards, the inputs and the outputs of the job).
    params:
        cmd=lambda wc, input, output: gen_command(wc, input, output),
    shell:
        "{params.cmd} &> {log}"
