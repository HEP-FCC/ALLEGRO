# maps.smk
# neighbour and noise maps of the calorimeters, used by the topo-clustering and by the digitisation
#
# Produces in the data folder (<outdir>/data, or reco: data_folder:), i.e. the --dataFolder of the reconstruction:
#   neighbours_map_<calorimeters>.root                         neighbours of each cell
#   capacitances_*.root, endcap_capacitances.root, noise_capa_ecal{barrel,endcap}/
#                                                              capacitances and electronics noise of the ECAL cells
#   cellNoise_map_electronicsNoiseLevel_<calorimeters>.root    noise of each cell
# and the symbolic links with the names expected by the reconstruction of FCC-config.
#
# The scripts write their outputs, with fixed names, in the directory where they run, and read there the outputs
# of the previous steps: all the jobs run in the data folder. As in geometry.smk, the geometry is read from $K4GEO
# and its changes are not seen by Snakemake (use --forcerun, or remove the outputs).

# options of neighbor_maps/neighbours.py for each map; the name of the file follows from the calorimeters
NEIGHBOUR_MAPS = {
    "ecalB_ecalE": "--ecalb --ecalec --link-ecal",
    "ecalB": "--ecalb",
    "ecalE": "--ecalec",
    "ecalB_ecalE_hcalB_hcalE": "--ecalb --hcalb --ecalec --hcalec --link-calos --link-ecal --link-hcal",
}
# calorimeters (--subdetectors of noise_maps/noise_map.py) of each noise map
_ECAL_NOISE_MAP = "ecalB_ECalBarrelModuleThetaMerged_ecalE_ECalEndcapTurbine"
_CALO_NOISE_MAP = _ECAL_NOISE_MAP + "_hcalB_HCalBarrelReadout_hcalE_HCalEndcapReadout"
NOISE_MAPS = {
    _ECAL_NOISE_MAP: "ecalb ecale",
    _CALO_NOISE_MAP: "ecalb ecale hcalb hcale",
}
# symbolic links {link: file} with the names expected by the reconstruction (the ECAL barrel and endcap
# topo-clustering can both use the combined ECAL noise map, since the noise tool indexes the cells by cellID),
# and to the electronics noise of the cells, needed with --addNoise
NEIGHBOUR_LINKS = {
    "neighbours_map_ecalB_thetamodulemerged.root": "neighbours_map_ecalB.root",
    "neighbours_map_ecalE_turbine.root": "neighbours_map_ecalE.root",
    "neighbours_map_ecalB_thetamodulemerged_ecalE_turbine_hcalB_hcalEndcap_phitheta.root":
        "neighbours_map_ecalB_ecalE_hcalB_hcalE.root",
}
NOISE_LINKS = {
    "cellNoise_map_electronicsNoiseLevel_ecalB_thetamodulemerged.root": f"cellNoise_map_electronicsNoiseLevel_{_ECAL_NOISE_MAP}.root",
    "cellNoise_map_endcapTurbine_electronicsNoiseLevel.root": f"cellNoise_map_electronicsNoiseLevel_{_ECAL_NOISE_MAP}.root",
    "elecNoise_ecalBarrelFCCee_theta.root": "noise_capa_ecalbarrel/elecNoise_ecalBarrelFCCee_theta.root",
    "elecNoise_ecalendcap.root": "noise_capa_ecalendcap/elecNoise_ecalendcap.root",
}
DATA_LINKS = {**NEIGHBOUR_LINKS, **NOISE_LINKS}

# all the files of each step (targets "neighbours" and "noise", inputs of the reconstruction with reco: maps: true)
NEIGHBOUR_FILES = [f"{DATA_DIR}/neighbours_map_{m}.root" for m in NEIGHBOUR_MAPS] + [f"{DATA_DIR}/{l}" for l in NEIGHBOUR_LINKS]
NOISE_FILES = [f"{DATA_DIR}/cellNoise_map_electronicsNoiseLevel_{m}.root" for m in NOISE_MAPS] + [f"{DATA_DIR}/{l}" for l in NOISE_LINKS]


rule neighbour_map:
    output:
        f"{DATA_DIR}/neighbours_map_{{calos}}.root",
    log:
        f"{DATA_DIR}/logs/neighbours_map_{{calos}}.log",
    benchmark:
        f"{DATA_DIR}/benchmarks/neighbours_map_{{calos}}.tsv"
    # only the maps above: the links (e.g. neighbours_map_ecalB_thetamodulemerged.root) are made by data_link
    wildcard_constraints:
        calos="|".join(NEIGHBOUR_MAPS),
    resources:
        mem_mb=4000,
    params:
        flags=lambda wc: NEIGHBOUR_MAPS[wc.calos],
    shell:
        "LOG=$(realpath {log}); cd {DATA_DIR}; "
        "k4run {ALLEGRO_DIR}/neighbor_maps/neighbours.py --detector {DETECTOR} {params.flags} &> $LOG"


rule ecal_barrel_capacitances:
    # capacitances of the cells of the ECAL barrel (analytical model, no geometry needed), with some plots
    output:
        f"{DATA_DIR}/capacitances_perSource_ecalBarrelFCCee_theta_update2025.root",
        expand(f"{DATA_DIR}/capa_{{source}}_update2025.{{ext}}", source=["detector", "shield", "trace"], ext=["pdf", "png"]),
    log:
        f"{DATA_DIR}/logs/ecal_barrel_capacitances.log",
    shell:
        "LOG=$(realpath {log}); cd {DATA_DIR}; "
        "python -u {ALLEGRO_DIR}/noise_maps/create_capacitance_file_theta_update2025.py &> $LOG"


def ecal_barrel_noise_sf(wc):
    """The electronics noise in energy units depends on the sampling fractions: those computed by the workflow
    with calibration: use: [sampling], otherwise those written in the script"""
    return [SF_JSON] if "sampling" in CALIB_USE else []


rule ecal_barrel_noise:
    # Electronics noise of the cells of the ECAL barrel, from their capacitances. The script has the sampling
    # fractions in its code: to use others, the job runs a copy of it where they are replaced.
    input:
        capacitances=rules.ecal_barrel_capacitances.output[0],
        # an input function can return an empty list: the rule then has no such input
        sf=ecal_barrel_noise_sf,
    output:
        f"{DATA_DIR}/noise_capa_ecalbarrel/elecNoise_ecalBarrelFCCee_theta.root",
        f"{DATA_DIR}/noise_capa_ecalbarrel/capacitances_ecalBarrelFCCee_theta.root",
    log:
        f"{DATA_DIR}/logs/ecal_barrel_noise.log",
    params:
        script=ALLEGRO_DIR / "noise_maps" / "create_noise_file_chargePreAmp_theta_update2025.py",
        script_copy="noise_capa_ecalbarrel/create_noise_file_chargePreAmp_theta_update2025.py",
        # absolute path, since the job changes directory
        sf=lambda wc, input: os.path.abspath(input.sf[0]) if input.sf else "",
    shell:
        "LOG=$(realpath {log}); cd {DATA_DIR}; SCRIPT={params.script}; "
        "if [ -n '{params.sf}' ]; then "
        "  SCRIPT={params.script_copy}; "
        "  python {WORKFLOW_DIR}/scripts/calibration_constants.py set-sf {params.script} $SCRIPT --name SFfcc --sf {params.sf} &> $LOG; "
        "fi; "
        "python -u $SCRIPT >> $LOG 2>&1"


rule ecal_endcap_noise:
    # capacitances and electronics noise of the cells of the ECAL endcap
    output:
        capacitances=f"{DATA_DIR}/endcap_capacitances.root",
        noise=f"{DATA_DIR}/noise_capa_ecalendcap/elecNoise_ecalendcap.root",
    log:
        f"{DATA_DIR}/logs/ecal_endcap_noise.log",
    benchmark:
        f"{DATA_DIR}/benchmarks/ecal_endcap_noise.tsv"
    resources:
        mem_mb=4000,
    shell:
        "LOG=$(realpath {log}); cd {DATA_DIR}; "
        "python -u {ALLEGRO_DIR}/noise_maps/create_capacitance_file_ecalendcap_simple.py {DETECTOR} &> $LOG; "
        "python -u {ALLEGRO_DIR}/noise_maps/create_noise_file_ecalendcap.py {DETECTOR} >> $LOG 2>&1"


rule noise_map:
    # noise of each cell of the calorimeters (the HCAL noise is a constant set in the script)
    input:
        barrel=rules.ecal_barrel_noise.output[0],
        endcap=rules.ecal_endcap_noise.output.noise,
    output:
        f"{DATA_DIR}/cellNoise_map_electronicsNoiseLevel_{{calos}}.root",
    log:
        f"{DATA_DIR}/logs/cellNoise_map_{{calos}}.log",
    benchmark:
        f"{DATA_DIR}/benchmarks/cellNoise_map_{{calos}}.tsv"
    wildcard_constraints:
        calos="|".join(NOISE_MAPS),
    resources:
        mem_mb=4000,
    params:
        subdetectors=lambda wc: NOISE_MAPS[wc.calos],
    shell:
        "LOG=$(realpath {log}); cd {DATA_DIR}; "
        "k4run {ALLEGRO_DIR}/noise_maps/noise_map.py --detector {DETECTOR} --subdetectors {params.subdetectors} &> $LOG"


rule data_link:
    # One rule for all the links: the wildcard {link} is constrained to their names, and the input function
    # gives the file each of them points to. localrule: the job is trivial and always runs where Snakemake runs,
    # also when the other jobs are sent to a batch system.
    input:
        lambda wc: f"{DATA_DIR}/{DATA_LINKS[wc.link]}",
    output:
        f"{DATA_DIR}/{{link}}",
    wildcard_constraints:
        link="|".join(l.replace(".", r"\.") for l in DATA_LINKS),
    localrule: True
    shell:
        # -r: link relative to the directory of the link, so that the data folder can be moved or copied
        "ln -sfr {input} {output}"
