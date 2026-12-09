# geometry.smk
# files derived from the description of the detector in k4geo: GDML file, compact files of the ECAL barrel for
# the calibration, material scans (X0 plots)
#
# Produces in <outdir>/geometry:
#   <detector>.gdml                                  GDML file of the full detector
#   xml/<ecal barrel>_{calibration,upstream}.xml     ECAL barrel for the sampling fractions and for the corrections
#   root/out_material_scan_<part>.root               material scan of <part> = tracker, ecal or all
#   python/material_scan_<part>.py                   ... and its steering file (with the scan of TGeo)
#   plots/{x0,lambda,depth}_vs_{costheta,theta}[_pos]_<part>.{pdf,png}
#
# These rules have no input files: the geometry is read from $K4GEO, which is known only inside the jobs (it is
# set by env.sh), so Snakemake cannot see when it changes. After a change of the geometry, run them again with
# --forcerun <rule> (the steps that depend on their outputs then follow), or remove their outputs.

GDML_FILE = f"{OUTDIR}/geometry/{DETECTOR_NAME}.gdml"


rule gdml:
    # a run of ddsim without events, which only loads the geometry and writes it
    output:
        GDML_FILE,
    log:
        f"{OUTDIR}/geometry/logs/gdml.log",
    benchmark:
        f"{OUTDIR}/geometry/benchmarks/gdml.tsv"
    resources:
        mem_mb=4000,
    shell:
        "ddsim --numberOfEvents 0 --enableGun --compactFile $K4GEO/{DETECTOR} --geometry.dumpGDML {output} "
        "--runType run &> {log}"


rule calibration_xml:
    # Compact files of the ECAL barrel with which the calibration samples are simulated: all the materials of the
    # calorimeter sensitive (sampling fractions), or the cryostat sensitive (energy lost upstream and downstream).
    # k4geo has a copy of them, to be remade when the ECAL barrel changes: here they are always made from the
    # compact file of the ECAL barrel, and written in the output directory (--outdir) without touching k4geo and
    # the scripts of ALLEGRO and FCC-config (--no-update).
    # Two outputs made by one job: asking for any of them runs the rule once.
    output:
        calibration=CALIB_XML["sampling"],
        upstream=CALIB_XML["upstream"],
    log:
        f"{OUTDIR}/geometry/logs/calibration_xml.log",
    shell:
        "python -u {ALLEGRO_DIR}/sampling_fractions/write_calibration_xml.py "
        "$K4GEO/{DETECTOR_DIR}/{ECAL_BARREL_XML}.xml --outdir {OUTDIR}/geometry/xml --no-update &> {log}"


# Material scans: maximum pseudorapidity and options of the scripts for each part of the detector. The material scan
# of k4SimGeant4 (geometry/material_scan.py) uses the navigation of TGeo, which cannot go through the layers of the
# drift chamber (https://github.com/key4hep/k4geo/issues/496): the script builds the drift chamber without its layers
# (only the material of its wires is then missing). calibration: x0: navigation chooses the scan:
#   tgeo    geometry/material_scan.py with k4run (TGeo, drift chamber without its layers): seconds per scan
#   geant4  geometry/material_scan_g4.py (g4PolarAngleScan of DD4hep, Geant4, complete geometry): minutes per scan
X0_CFG = CALIB_CFG.get("x0") or {}
X0_NAVIGATION = X0_CFG.get("navigation", "tgeo")
if X0_NAVIGATION not in ("tgeo", "geant4"):
    raise ValueError(f"calibration: x0: navigation: {X0_NAVIGATION} (tgeo or geant4)")
MATERIAL_SCANS = {
    "tracker": dict(etamax=2.7, args="--trackeronly"),
    "ecal": dict(etamax=2.9, args=f"--ecalonly --ecalbarrelXML {ECAL_BARREL_XML}.xml"),
    "all": dict(etamax=2.7, args=""),
}
# expand() fills a pattern with all the combinations of the values of its fields, giving a list of files
X0_PLOTS = expand(f"{OUTDIR}/geometry/plots/{{plot}}_vs_{{var}}{{pos}}_{{part}}.{{ext}}", plot=["x0", "lambda", "depth"],
                  var=["costheta", "theta"], pos=["", "_pos"], part=list(MATERIAL_SCANS), ext=["pdf", "png"])


rule material_scan:
    # Material crossed by straight lines from the origin, in intervals of 0.1 in eta up to etamax, averaged over phi,
    # in the format of the material scan of k4SimGeant4 (read by material_plots). With TGeo, the steering file has
    # placeholders (#suffix, #etamax, #etabinning) for the output file and the range of the scan: the job fills them in
    # a copy (python/material_scan_<part>.py). With Geant4, geantinos are shot in random directions (calibration: x0:
    # events_per_bin per interval, with a fixed seed).
    input:
        ALLEGRO_DIR / "geometry" / ("material_scan.py" if X0_NAVIGATION == "tgeo" else "material_scan_g4.py"),
    output:
        root=f"{OUTDIR}/geometry/root/out_material_scan_{{part}}.root",
    log:
        f"{OUTDIR}/geometry/logs/material_scan_{{part}}.log",
    benchmark:
        f"{OUTDIR}/geometry/benchmarks/material_scan_{{part}}.tsv"
    # a constraint given in a rule applies only to it: without it, {part} would match any string
    wildcard_constraints:
        part="|".join(MATERIAL_SCANS),
    resources:
        mem_mb=4000 if X0_NAVIGATION == "tgeo" else 10000,
    params:
        etamax=lambda wc: MATERIAL_SCANS[wc.part]["etamax"],
        args=lambda wc: MATERIAL_SCANS[wc.part]["args"],
        steering=f"{OUTDIR}/geometry/python/material_scan_{{part}}.py",
        events=int(X0_CFG.get("events_per_bin", 200)),
        seed=int(X0_CFG.get("seed", 12345)),
    shell:
        ("mkdir -p $(dirname {params.steering}); "
         "sed -e \"s%out_material_scan_#suffix.root%$(realpath -m {output.root})%\" -e 's%#etamax%{params.etamax}%' "
         "-e 's%#etabinning%0.1%' {input} > {params.steering}; "
         "k4run {params.steering} {params.args} &> {log}")
        if X0_NAVIGATION == "tgeo" else
        ("python -u {input} {params.args} --etaMax {params.etamax} --etaBinning 0.1 --eventsPerBin {params.events} "
         "--seed {params.seed} --output {output.root} &> {log}")


rule material_plots:
    # Plots of the material (in X0, in interaction lengths and in cm) as a function of cos(theta) and of theta.
    # The script writes them in plots/material/ of the directory where it runs: the job runs it in a temporary
    # directory and moves the plots, so that the three scans can be plotted at the same time.
    input:
        scan=f"{OUTDIR}/geometry/root/out_material_scan_{{part}}.root",
        # the plots are made again when the script changes
        script=ALLEGRO_DIR / "geometry" / "material_plot_vs_theta.py",
    output:
        expand(f"{OUTDIR}/geometry/plots/{{plot}}_vs_{{var}}{{pos}}_{{{{part}}}}.{{ext}}", plot=["x0", "lambda", "depth"],
               var=["costheta", "theta"], pos=["", "_pos"], ext=["pdf", "png"]),
    log:
        f"{OUTDIR}/geometry/logs/material_plots_{{part}}.log",
    wildcard_constraints:
        part="|".join(MATERIAL_SCANS),
    params:
        plots=f"{OUTDIR}/geometry/plots",
    shell:
        "SCAN=$(realpath {input.scan}); LOG=$(realpath {log}); PLOTS=$(realpath {params.plots}); "
        "TMP=$(mktemp -d -p $PLOTS .{wildcards.part}_XXXXXX); cd $TMP; "
        "python -u {input.script} --f $SCAN --s _{wildcards.part} -c 1.0 &> $LOG; "
        "python -u {input.script} --f $SCAN --s _{wildcards.part} -t 0.0 >> $LOG 2>&1; "
        "mv plots/material/* $PLOTS/; cd $PLOTS; rm -r $TMP"
