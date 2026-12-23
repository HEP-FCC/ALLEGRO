# calibration.smk
# calibration constants of the ECAL barrel: sampling fractions of the layers, and corrections for the energy
# lost upstream (in the cryostat and in the noble liquid in front of the first layer) and downstream of the
# calorimeter
#
# Both are derived from electrons simulated in the ECAL barrel alone, the calibration samples "sampling" and
# "upstream" (calibration: sampling: and calibration: upstream: in the configuration, see common.smk): their
# simulation jobs are those of the rule simulate, with the compact files made by the rule calibration_xml.
# The calibration samples "sampling_vs_energy" and "sampling_vs_theta" check that the sampling fractions do not
# depend on the energy and on the direction of the particles; their results are only plots.
#
#   sampling:  simulate -> sampling_histograms (one job per simulation job) -> merge_calibration
#                -> sampling_fractions (one job per point) -> sampling_fractions_reference
#   sampling_vs_{energy,theta}:  simulate -> sampling_histograms -> merge_calibration
#                -> sampling_fractions_study (one job for all the points)
#   upstream:  simulate -> upstream_energy (one job per simulation job) -> merge_calibration
#                -> upstream_fits (one job per point) -> upstream_fit_results -> upstream_corrections
#
# Produces:
#   <outdir>/sampling/histograms/<point>.root      energy deposited in each layer, active and total
#   <outdir>/sampling/fractions/<point>/SF.json    sampling fractions of the point, with their plots
#   <outdir>/sampling/SF.json                      sampling fractions of the reference point
#   <outdir>/upstream/energy/<point>.root          energy in the layers, in the cryostat, upstream and downstream
#   <outdir>/upstream/fits/<point>.json            fits of the energy lost vs the energy in the first/last layer
#   <outdir>/upstream/fit_results.json             ... for all the points
#   <outdir>/upstream/corr_params_1d.json          parameters of the corrections as a function of the energy
#   <outdir>/upstream/plots/                       plots of all the fits
#   <outdir>/sampling_vs_{energy,theta}/plots/     sampling fractions vs energy or theta (and histograms/<point>.root)
# With calibration: use: the constants are then used by the next steps instead of those written in the scripts
# (the sampling fractions for the corrections, for the noise of the ECAL barrel and for the reconstruction; the
# corrections for the reconstruction).

SF_JSON = f"{OUTDIR}/sampling/SF.json"
CORRECTIONS_JSON = f"{OUTDIR}/upstream/corr_params_1d.json"
# compact files of a calibration sample (--GeoSvc.detectors of k4run): as in its simulation
CALIB_DETECTORS = f"$K4GEO/{DETECTOR_DIR}/DectEmptyMaster.xml $(realpath {{input.xml}})"


def calib_points(name):
    """Names of the points of a calibration sample, after checking its configuration"""
    table = sim_table(name)
    for point, entry in table.items():
        p = entry["point"]
        if p["emin"] is None or p["emin"] != p["emax"]:
            raise ValueError(f"calibration: {name}: the energies of the points must be fixed (energies: [...])")
    if name == "upstream" and len({entry["point"]["particle"] for entry in table.values()}) > 1:
        raise ValueError("calibration: upstream: the corrections are derived from one particle type")
    return list(table)


def calib_energy(name, point):
    """Energy (GeV) of a point of a calibration sample"""
    return sim_table(name)[point]["point"]["emin"] / 1000


def calib_chunks(name, product, point):
    """Files of all the jobs of a point of a calibration sample"""
    return [f"{OUTDIR}/{name}/{product}/{point}/chunk{c['index']}.root" for c in sim_table(name)[point]["chunks"]]


def reference_point():
    """Point whose sampling fractions are used by the following steps: calibration: sampling: reference:, or the
    last one (as for runParallel.py, where each point overwrites the SF.json of the previous ones)"""
    points = calib_points("sampling")
    reference = sample_cfg("sampling").get("reference", points[-1])
    if reference not in points:
        raise ValueError(f"calibration: sampling: reference: {reference} is not one of the points ({', '.join(points)})")
    return reference


rule sampling_histograms:
    # Histograms of the energy deposited in the active and in the passive materials of each layer, for the events
    # of one simulation job of one of the samples of SAMPLING_SAMPLES. The EDM output is not used.
    input:
        sim=f"{OUTDIR}/{{sample}}/sim/{{point}}/chunk{{chunk}}.root",
        xml=CALIB_XML["sampling"],
    output:
        hist=chunk_output("calib", f"{OUTDIR}/{{sample}}/histograms/{{point}}/chunk{{chunk}}.root"),
        edm=temp(f"{OUTDIR}/{{sample}}/histograms/{{point}}/chunk{{chunk}}_edm.root"),
    log:
        f"{OUTDIR}/{{sample}}/logs/histograms/{{point}}/chunk{{chunk}}.log",
    benchmark:
        f"{OUTDIR}/{{sample}}/benchmarks/histograms/{{point}}/chunk{{chunk}}.tsv"
    wildcard_constraints:
        sample="|".join(SAMPLING_SAMPLES),
    resources:
        mem_mb=4000,
    # as the reconstruction: before new simulation jobs, so that the temporary simulation files are deleted soon
    priority: 1
    params:
        nevt=lambda wc: sim_table(wc.sample)[wc.point]["chunks"][int(wc.chunk)]["nevt"],
        energy=lambda wc: calib_energy(wc.sample, wc.point),
    shell:
        "k4run {ALLEGRO_DIR}/sampling_fractions/fcc_ee_samplingFraction_inclinedEcal.py -n {params.nevt} "
        f"--GeoSvc.detectors {CALIB_DETECTORS} "
        "--hists.energyAxis {params.energy} --IOSvc.Input {input.sim} "
        "--THistSvc.Output \"rec DATAFILE='{output.hist}' TYP='ROOT' OPT='RECREATE'\" "
        "--IOSvc.Output {output.edm} &> {log}"


rule upstream_energy:
    # Energy deposited in the layers and in the cryostat, upstream and downstream of the calorimeter, for the events
    # of one simulation job. The energy in the layers is calibrated with the sampling fractions: those of the
    # script, or those computed above with calibration: use: [sampling]. In that case SF.json is an input of the
    # job, which reads it when it runs: it does not exist yet when Snakemake computes the parameters of the jobs.
    input:
        sim=f"{OUTDIR}/upstream/sim/{{point}}/chunk{{chunk}}.root",
        xml=CALIB_XML["upstream"],
        sf=lambda wc: [SF_JSON] if "sampling" in CALIB_USE else [],
    output:
        chunk_output("calib", f"{OUTDIR}/upstream/energy/{{point}}/chunk{{chunk}}.root"),
    log:
        f"{OUTDIR}/upstream/logs/energy/{{point}}/chunk{{chunk}}.log",
    benchmark:
        f"{OUTDIR}/upstream/benchmarks/energy/{{point}}/chunk{{chunk}}.tsv"
    resources:
        mem_mb=4000,
    priority: 1
    params:
        nevt=lambda wc: sim_table("upstream")[wc.point]["chunks"][int(wc.chunk)]["nevt"],
    shell:
        "SF=''; "
        "if [ -n '{input.sf}' ]; then "
        "  SF=\"--energyInLayers.samplingFractions $(python {WORKFLOW_DIR}/scripts/calibration_constants.py print-sf {input.sf})\"; "
        "fi; "
        "k4run {ALLEGRO_DIR}/upstream/fcc_ee_upstream_inclinedEcal.py -n {params.nevt} "
        f"--GeoSvc.detectors {CALIB_DETECTORS} "
        "--IOSvc.Input {input.sim} --IOSvc.Output {output} $SF &> {log}"


rule merge_calibration:
    # Merge the files of the jobs of a point, as the rule merge for the simulation and the reconstruction:
    # {product} is histograms (samples of the sampling fractions) or energy (upstream).
    input:
        lambda wc: calib_chunks(wc.sample, wc.product, wc.point),
    output:
        f"{OUTDIR}/{{sample}}/{{product}}/{{point}}.root",
    log:
        f"{OUTDIR}/{{sample}}/logs/{{product}}/{{point}}_merge.log",
    wildcard_constraints:
        sample="|".join(SAMPLING_SAMPLES + ["upstream"]),
        product="histograms|energy",
    params:
        # the files of histograms have no events: only check that the merged file can be read
        nevt=lambda wc: sim_table(wc.sample)[wc.point]["nevt"] if wc.product == "energy" else "",
    shell:
        "hadd -f {output} {input} &> {log} "
        "|| echo \"WARNING: hadd exited with code $?, checking the output\" >> {log}; "
        "python {WORKFLOW_DIR}/scripts/check_events.py {output} {params.nevt} >> {log} 2>&1"


rule sampling_fractions:
    # Sampling fraction of each layer (mean of the distribution of active/total energy) for one point, with plots.
    # The script takes the energy in GeV as an integer, used only in the plots.
    input:
        f"{OUTDIR}/sampling/histograms/{{point}}.root",
    output:
        json=f"{OUTDIR}/sampling/fractions/{{point}}/SF.json",
        plots=multiext(f"{OUTDIR}/sampling/fractions/{{point}}/sampling_fraction", "_plots.pdf", "_plots.png", ".root"),
    log:
        f"{OUTDIR}/sampling/logs/fractions/{{point}}.log",
    params:
        energy=lambda wc: int(calib_energy("sampling", wc.point)),
        outdir=lambda wc: f"{OUTDIR}/sampling/fractions/{wc.point}",
    shell:
        "python -u {ALLEGRO_DIR}/sampling_fractions/FCC_calo_analysis_cpp/plot_samplingFraction.py {input} {params.energy} "
        "--preview -outputfolder {params.outdir} --noFits --json {output.json} &> {log}"


rule sampling_fractions_reference:
    # the sampling fractions used by the other steps: those of the reference point
    input:
        lambda wc: f"{OUTDIR}/sampling/fractions/{reference_point()}/SF.json",
    output:
        SF_JSON,
    localrule: True
    shell:
        "cp {input} {output}"


def sampling_study_plots(name):
    """Output (a directory) of the sampling fractions vs energy or vs theta"""
    return f"{OUTDIR}/{name}/plots"


def sampling_study_args(wc):
    """Arguments of plot_samplingFraction.py for the sampling fractions vs energy or vs theta: the name of the
    merged files of the points, with ? in place of the energy or of the angle, the values that replace it (-r),
    and the values on the x axis of the plots (energies in GeV or angles in degrees, as integers)"""
    table = sim_table(wc.sample)
    points = [entry["point"] for entry in table.values()]
    var = "energy" if wc.sample == "sampling_vs_energy" else "theta"
    if len({p["particle"] for p in points}) > 1:
        raise ValueError(f"calibration: {wc.sample}: one particle type only")
    if var == "energy":
        other, values = {p["tmin"] for p in points}, [p["emin"] for p in points]
        if any(e % 1000 for e in values):
            raise ValueError(f"calibration: {wc.sample}: the energies must be multiples of 1 GeV (integers in the plots)")
        axis = [int(e // 1000) for e in values]
    else:
        other, values = {p["emin"] for p in points}, [p["tmin"] for p in points]
        if any(t != int(t) for t in values):
            raise ValueError(f"calibration: {wc.sample}: the angles must be integers")
        axis = [int(t) for t in values]
    if len(other) > 1 or any(p["tmin"] != p["tmax"] for p in points):
        raise ValueError(f"calibration: {wc.sample}: several {var} values at one fixed "
                         f"{'theta (thetas: [..], theta_range: null)' if var == 'energy' else 'energy'}")
    # the point names are <particle>_E<energy in MeV>_th<theta>, see sim_table
    p = points[0]
    pattern = f"{p['particle']}_E?_th{fmt(p['tmin'])}" if var == "energy" else f"{p['particle']}_E{p['emin']}_th?"
    regex = [str(v) for v in values] if var == "energy" else [fmt(v) for v in values]
    return dict(pattern=f"{OUTDIR}/{wc.sample}/histograms/{pattern}.root", axis=" ".join(map(str, axis)),
                regex=" ".join(regex), theta="--theta" if var == "theta" else "")


rule sampling_fractions_study:
    # Sampling fraction of each layer as a function of the energy or of the angle of the electrons, fitted with a
    # straight line (sampling_fraction_vs_{energy,theta}_layer<n>.png), and for all the points
    # (sampling_fraction_plots.{pdf,png}). The output is the directory of the plots: its content depends on the
    # number of layers, and it is deleted by Snakemake before the job runs, so that no old plot is left.
    input:
        lambda wc: [f"{OUTDIR}/{wc.sample}/histograms/{p}.root" for p in calib_points(wc.sample)],
    output:
        directory(f"{OUTDIR}/{{sample}}/plots"),
    log:
        f"{OUTDIR}/{{sample}}/logs/plots.log",
    wildcard_constraints:
        sample="sampling_vs_energy|sampling_vs_theta",
    params:
        args=sampling_study_args,
    shell:
        "mkdir -p {output}; "
        "python -u {ALLEGRO_DIR}/sampling_fractions/FCC_calo_analysis_cpp/plot_samplingFraction.py "
        # quotes: the ? of the file name is replaced by the script, not by the shell
        "'{params.args[pattern]}' {params.args[axis]} -r {params.args[regex]} --preview -outputfolder {output} "
        "--plotSFvsEnergy {params.args[theta]} --noFits &> {log}"


def upstream_fit_ranges(wc):
    """Ranges of the energy in the first and in the last layer (GeV) where the energy lost upstream and downstream
    is fitted, as in runParallel.py"""
    e = calib_energy("upstream", wc.point)
    scale = 1 + math.log10(e)
    down_max = 0.04 * e * (math.log10(e) if e >= 10 else 1)
    return dict(up=f"--func-from {0.002 * scale} --func-to {0.015 * scale}", down=f"--func-from 0.005 --func-to {down_max}")


rule upstream_fits:
    # For one energy: fit of the energy lost upstream as a function of the energy in the first layer (straight
    # line), and of the energy lost downstream as a function of the energy in the last layer (parabola). The
    # script adds the results of each fit to the JSON file. It does not fail when a fit cannot be done (too few
    # events): this is detected by the next rule.
    input:
        f"{OUTDIR}/upstream/energy/{{point}}.root",
    output:
        f"{OUTDIR}/upstream/fits/{{point}}.json",
    log:
        f"{OUTDIR}/upstream/logs/fits/{{point}}.log",
    params:
        ranges=upstream_fit_ranges,
    shell:
        "mkdir -p {OUTDIR}/upstream/plots; "
        "{ALLEGRO_DIR}/upstream/cec_process_events -i {input} -t upstream --plot-file-format png -o {output} "
        "--plot-directory {OUTDIR}/upstream/plots {params.ranges[up]} &> {log}; "
        "{ALLEGRO_DIR}/upstream/cec_process_events -i {input} -t downstream --function pol2 --plot-file-format png -o {output} "
        "--plot-directory {OUTDIR}/upstream/plots {params.ranges[down]} >> {log} 2>&1; "
        # the script does not create the file if no fit could be done
        "[ -s {output} ] || (echo 'ERROR: no fit result (too few events?)' >> {log}; false)"


rule upstream_fit_results:
    # Collect the fits of all the energies in one file, in the format written by the script when it is run on
    # all of them in turn.
    input:
        lambda wc: [f"{OUTDIR}/upstream/fits/{p}.json" for p in calib_points("upstream")],
    output:
        f"{OUTDIR}/upstream/fit_results.json",
    run:
        results = []
        for fname in input:
            with open(fname) as f:
                fits = json.load(f)["results"]
            if {fit["type"] for fit in fits} != {"upstream", "downstream"}:
                raise ValueError(f"{fname}: upstream or downstream fit missing (too few events?), see the log of the fits")
            results += fits
        with open(output[0], "w") as f:
            json.dump({"results": results}, f, indent=4)


rule upstream_corrections:
    # Fit of the dependence on the energy of the parameters found above: the results are the six parameters of
    # the upstream correction and the six of the downstream one. The script uses the points with a mean theta of
    # 90 degrees and writes corr_params_1d.json in the directory of the plots; it skips, with a warning, the
    # parameters with less than three energies: the last command checks that all of them are there.
    input:
        rules.upstream_fit_results.output,
    output:
        CORRECTIONS_JSON,
    log:
        f"{OUTDIR}/upstream/logs/corrections.log",
    params:
        plots=f"{OUTDIR}/upstream/plots",
    shell:
        "mkdir -p {params.plots}; rm -f {params.plots}/corr_params_1d.json; "
        "{ALLEGRO_DIR}/upstream/cec_derive1 -i {input} -t upstream --plot-file-format png --plot-directory {params.plots} "
        "--functions '[0]+[1]/(x-[2])' '[0]+[1]/(x-[2])' &> {log}; "
        "{ALLEGRO_DIR}/upstream/cec_derive1 -i {input} -t downstream --plot-file-format png --plot-directory {params.plots} "
        "--functions '[0]+[1]*x' '[0]+[1]/sqrt(x)' '[0]+[1]/x' >> {log} 2>&1; "
        "mv {params.plots}/corr_params_1d.json {output}; "
        "python {WORKFLOW_DIR}/scripts/calibration_constants.py print-corrections {output} >> {log} 2>&1"
