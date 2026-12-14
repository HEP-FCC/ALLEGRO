# generation.smk
# event generation in HepMC3 format, for the samples that do not use the particle gun of ddsim:
# - pythia8: Pythia8 with a command file of FCC-config (downloaded from GitHub, by default from the branch winter2023,
#   or from the FCC-config of env.sh), or another one
# - whizard: Whizard with a card of FCC-config (downloaded from GitHub, by default from the branch winter2023), or
#   another one; the events are written in StdHep format (chunk<n>.stdhep instead of chunk<n>.hepmc3)
# - displaced_photons: ALLEGRO/utils/generate_displaced_photons.py (a different vertex in every event)
# - gun with energy_distribution: log: ALLEGRO/utils/generate_particle_gun.py (the particle gun of ddsim, with the
#   momentum uniform in log(p))
#
# Produces <outdir>/<sample>/gen/<point>/chunk<n>.hepmc3, read by the simulation job with the same
# sample/point/chunk (see simulation.smk).
#
# Cards of Pythia8 and Whizard: those of the official FCC-ee productions are in the branch winter2023 of FCC-config
# (FCCee/Generator/Pythia8 and FCCee/Generator/Whizard/v3.0.3), which is not the FCC-config used for the
# reconstruction (that of the software stack, or the local one). The card of each process is then downloaded from
# GitHub, at the branch, tag or commit given by pythia8_ref or whizard_ref (default winter2023; a commit makes the
# production reproducible even if the branch changes), and saved in <outdir>/<sample>/cards. With pythia8_ref: local
# the command files of the FCC-config of env.sh ($FCCCONFIG/Generator/Pythia8) are used instead. Other cards can be
# given with cards: {<process>: <file>}.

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


CARDS_URL = "https://raw.githubusercontent.com/HEP-FCC/FCC-config/{ref}/FCCee/Generator/"
CARD_EXT = {"pythia8": "cmd", "whizard": "sin"}


def custom_card(name, process):
    """Card given for a process in cards: of the sample (absolute path), or None for the card of FCC-config"""
    card = (sample_cfg(name).get("cards") or {}).get(process)
    return os.path.abspath(card) if card else None


def card_url(name, process):
    """URL of the card of a process in FCC-config, or None for a card given in cards: or (pythia8_ref: local) in the
    FCC-config of env.sh"""
    s = sample_cfg(name)
    if custom_card(name, process):
        return None
    if s["generator"] == "pythia8":
        ref = s.get("pythia8_ref", "winter2023")
        return None if ref == "local" else CARDS_URL.format(ref=ref) + f"Pythia8/{process}.cmd"
    return CARDS_URL.format(ref=s.get("whizard_ref", "winter2023")) + f"Whizard/{s.get('whizard_version', 'v3.0.3')}/{process}.sin"


def card_file(name, process):
    """Card of a process as input of the generation jobs (made by the rule generator_card), or None when the command
    file of the FCC-config of env.sh is used: it is found only in the job ($FCCCONFIG is set by env.sh), like the
    geometry"""
    gen = sample_cfg(name)["generator"]
    if custom_card(name, process) or card_url(name, process):
        return f"{OUTDIR}/{name}/cards/{process}.{CARD_EXT[gen]}"
    return None


rule generator_card:
    # Card of a process: downloaded, or copied from cards: (then an input, so that the card is copied again, and the
    # events generated again, if it changes). It runs on the machine where Snakemake runs (localrules in the
    # Snakefile), which has access to the network also when the jobs run on batch nodes. Since the URL is a param, the
    # card is downloaded again (and the events generated again) if pythia8_ref, whizard_ref or whizard_version change.
    input:
        lambda wc: [custom_card(wc.sample, wc.point)] if custom_card(wc.sample, wc.point) else [],
    output:
        f"{OUTDIR}/{{sample}}/cards/{{point}}.{{ext}}",
    wildcard_constraints:
        ext="cmd|sin",
    params:
        url=lambda wc: card_url(wc.sample, wc.point),
    run:
        import shutil
        import urllib.request
        if input:
            shutil.copyfile(input[0], output[0])
        else:
            try:
                with urllib.request.urlopen(params.url, timeout=60) as r, open(output[0], "wb") as f:
                    f.write(r.read())
            except Exception as e:
                raise RuntimeError(f"cannot download the card {params.url} (wrong process name, or wrong branch, tag "
                                   f"or commit of FCC-config?): {e}")


def gen_inputs(wc):
    """Inputs of a generation job: they depend on the generator of the sample (see unpack below)"""
    gen = sample_cfg(wc.sample).get("generator", "gun")
    if gen == "pythia8":
        inputs = dict(exe=f"{OUTDIR}/.bin/pythia8_hepmc")
        # the card is an input (unless it is taken from $FCCCONFIG): the events are generated again if it changes
        cmnd = card_file(wc.sample, sim_table(wc.sample)[wc.point]["point"]["process"])
        if cmnd:
            inputs["cmnd"] = cmnd
        return inputs
    if gen == "displaced_photons":
        return dict(exe=ALLEGRO_DIR / "utils" / "generate_displaced_photons.py")
    if gun_from_hepmc(wc.sample):
        return dict(exe=ALLEGRO_DIR / "utils" / "generate_particle_gun.py")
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
    if s.get("generator", "gun") == "gun":
        # energy_distribution: log (see gun_from_hepmc in common.smk): same momenta and angles as the gun of ddsim
        return (f"python -u {input.exe} -n {c['nevt']} -o {output} --seed {c['seed']} --pdg {PDG_CODES[p['particle']]} "
                f"--momentumMin {c['emin'] / 1000.} --momentumMax {c['emax'] / 1000.} --thetaMin {p['tmin']} "
                f"--thetaMax {p['tmax']}")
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


rule generate_whizard:
    # Whizard compiles the matrix element of the process and integrates it in each job (~1 minute for 2 -> 3
    # processes) before generating the events. It writes many files: it runs in a temporary directory
    # (in $TMPDIR, e.g. on the local disk of a batch node), from which only the events are moved to the output.
    input:
        card=f"{OUTDIR}/{{sample}}/cards/{{point}}.sin",
        script=WORKFLOW_DIR / "scripts" / "whizard_card.py",
    output:
        chunk_output("gen", f"{OUTDIR}/{{sample}}/gen/{{point}}/chunk{{chunk}}.stdhep"),
    log:
        f"{OUTDIR}/{{sample}}/logs/gen/{{point}}/chunk{{chunk}}.log",
    params:
        nevt=lambda wc: sim_chunk(wc)["nevt"],
        seed=lambda wc: sim_chunk(wc)["seed"],
    shell:
        "OUT=$(realpath -m {output}); LOG=$(realpath -m {log}); CARD=$(realpath {input.card}); "
        "WORK=$(mktemp -d); trap 'rm -rf $WORK' EXIT; cd $WORK && "
        "python {input.script} $CARD job.sin --events {params.nevt} --seed {params.seed} --sample events &> $LOG && "
        "whizard job.sin >> $LOG 2>&1 && mv events.stdhep $OUT"
