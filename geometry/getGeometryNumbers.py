#
# numbers of the geometry of the detector (dimensions, layers, readout segmentation), saved in a json file used by
# - the scripts of the noise of the ECAL barrel (create_capacitance_file_ecalbarrel.py and
#   create_noise_file_ecalbarrel.py, with --geometry), so that the noise corresponds to the simulated cells
# - the event display calodisplay (with --constants, or <geometry>.constants.json next to its geometry file)
#
# execute script with (Key4hep environment set up)
# python getGeometryNumbers.py --log LOG [--compact XML] [--ecal-barrel-xml XML] [--output JSON]
#
# The numbers are retrieved from:
# - the log of a dry run of ddsim (0 events), e.g. the one that writes the GDML file of the detector:
#   ddsim --numberOfEvents 0 --enableGun --compactFile $K4GEO/FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml \
#         --geometry.dumpGDML ALLEGRO_o1_v03.gdml --runType run > ALLEGRO_o1_v03_gdml.log 2>&1
#   for the numbers of the ECAL barrel as built by its detector constructor (e.g. the number of planes, calculated from
#   the other parameters);
# - the compact files, loaded with DD4hep (by default the compact file processed by ddsim, from the log): the constants
#   and the parameters of the readout segmentations;
# - the compact file of the ECAL barrel (by default the one, among the compact file of the detector and the files that
#   it includes, that describes the ECalBarrel detector): the lengths of the layers along the electrode, which are not
#   printed by the detector constructor.
#
# The keys are
# - for the ECAL barrel, those of the noise scripts: ecal_active_rmin_mm, ecal_active_thickness_mm,
#   absorber_thickness_mm, pcb_thickness_mm, electrode_inclination_deg, Nplanes, active_material,
#   readoutLayerParallelLengths, total_electrode_length_mm, grid_size_theta, offset_theta, stripLayer, theta_merging,
#   module_merging (also used by calodisplay, except the absorber and the PCB, the active material and the merging);
#   and detector, compact_file
# - for calodisplay, those listed in DetectorGeometry::constantEntries of calodisplay: e.g. solenoid_field_T,
#   ecal_barrel_merged_cells_theta, ecal_endcap_offset_rho_mm, hcal_barrel_offset_r_mm, muon_grid_size_theta, ...
# The suffix of a key gives the units of its value (mm, deg, T), the angles without suffix are in rad.
#
# Exits with an error if a number needed by the noise scripts is missing; the numbers of the other subdetectors that
# are missing (e.g. a subdetector that is not in the detector) are only reported.

import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

parser = argparse.ArgumentParser(description="Extract the numbers of the geometry of the detector used by the noise "
                                 "scripts of the ECAL barrel and by the event display")
parser.add_argument("--log", required=True, help="log of a dry run of ddsim (e.g. the one that writes the GDML file)")
parser.add_argument("--compact", help="compact file of the detector (default: the one processed by ddsim, from the log)")
parser.add_argument("--ecal-barrel-xml", help="compact file of the ECAL barrel (default: the one describing the "
                    "ECalBarrel detector, among the compact file of the detector and the files that it includes)")
parser.add_argument("--output", help="output json file (default: <detector>.constants.json, with <detector> the name "
                    "of the compact file of the detector without .xml)")
args = parser.parse_args()

# the numbers needed by the noise scripts of the ECAL barrel (create_capacitance_file_ecalbarrel.py)
noise_parameters = ["ecal_active_rmin_mm",
                    "ecal_active_thickness_mm",
                    "absorber_thickness_mm",
                    "pcb_thickness_mm",
                    "grid_size_theta",
                    "offset_theta",
                    "stripLayer",
                    "theta_merging",
                    "module_merging",
                    "electrode_inclination_deg",
                    "Nplanes",
                    "readoutLayerParallelLengths",
                    "total_electrode_length_mm",
                    "active_material",
                    "detector"]

numbers = {}
missing = []

# ---------------------------------------------------------------------------------------------------------------------
# ECAL barrel as built: from the log of the dry run
# ---------------------------------------------------------------------------------------------------------------------
print("Reading the numbers of the ECAL barrel from", args.log)
active_elements = False
compact_from_log = None
with open(args.log, 'r') as file:
    for line in file:
        # the first xml file processed is the compact file of the detector (e.g. ALLEGRO_o1_v03.xml)
        if "Processing XML file:" in line and compact_from_log is None:
            match = re.search(r'Processing XML file:\s*(?:file:)?(\S+\.xml)', line)
            if match:
                compact_from_log = match.group(1)

        # name of the detector constructor in the log (older versions: createECalBarrelInclined)
        if not ("ECalBarrel_NobleLiquid_InclinedTrapezoids" in line or "createECalBarrelInclined" in line):
            continue

        # active material (LAr, LKr): the first "material =" line after "Active elements:"
        if "Active elements:" in line:
            active_elements = True
        elif active_elements and "material =" in line and "active_material" not in numbers:
            match = re.search(r'material =\s*(\S+)', line)
            if match:
                numbers["active_material"] = match.group(1)

        # Use regex to match the numbers in each relevant line
        if "ECAL calorimeter volume rmin (cm)" in line:
            match = re.search(r'rmin \(cm\) =\s+([\d.]+)', line)
            if match:
                numbers["ecal_active_rmin_mm"] = float(match.group(1)) * 10.0

        if "ECAL thickness of calorimeter (cm)" in line:
            match = re.search(r'thickness of calorimeter \(cm\) =\s+([\d.]+)', line)
            if match:
                numbers["ecal_active_thickness_mm"] = float(match.group(1)) * 10.0

        # the thickness of the absorber at the inner radius (older versions: constant thickness)
        if "total thickness of absorber" in line:
            match = re.search(r'total thickness of absorber(?: at inner radius)? \(cm\) =\s+([\d.]+)', line)
            if match:
                numbers["absorber_thickness_mm"] = float(match.group(1)) * 10.0

        if "thickness of readout planes" in line:
            match = re.search(r'thickness of readout planes \(cm\) =\s+([\d.]+)', line)
            if match:
                numbers["pcb_thickness_mm"] = float(match.group(1)) * 10.0

        if "rotation angle (radians)" in line:
            match = re.search(r'\(degrees\) =\s+([\d.]+)', line)
            if match:
                numbers["electrode_inclination_deg"] = float(match.group(1))

        if "number of planes (calculated)" in line:
            match = re.search(r'number of planes \(calculated\) =\s+(\d+)', line)
            if match:
                numbers["Nplanes"] = int(match.group(1))

compact = args.compact if args.compact else compact_from_log
if not compact:
    print("ERROR: the compact file of the detector is not in the log, give it with --compact")
    sys.exit(1)
numbers["compact_file"] = compact
numbers["detector"] = os.path.splitext(os.path.basename(compact))[0]

# ---------------------------------------------------------------------------------------------------------------------
# constants and readout segmentations: from the compact files, loaded with DD4hep
# ---------------------------------------------------------------------------------------------------------------------
print("Loading the detector from", compact)
import dd4hep  # noqa: E402 (slow import, after the parsing of the arguments)
import ROOT  # noqa: E402

detector = dd4hep.Detector.getInstance()
detector.fromXML(compact)


def evaluate(expression, unit="1"):
    """value of an expression of the compact files (constants, units), in the given unit"""
    return ROOT.dd4hep._toDouble(f"({expression})/({unit})")


def add_constants(keys):
    """add the constants of the compact files: keys is a list of (key, expression, unit, type)"""
    for key, expression, unit, kind in keys:
        try:
            value = evaluate(expression, unit)
        except Exception:
            missing.append(key)
            continue
        numbers[key] = int(round(value)) if kind is int else value


def segmentation_parameters(detector_name, segmentation_type):
    """parameters of the readout segmentation of a subdetector (in the units of DD4hep), or None if the subdetector or
    its readout are not in the detector, or its segmentation is not of the given type"""
    if detector_name not in [str(name) for name, _ in detector.detectors()]:
        print(f"WARNING: no subdetector {detector_name} in the detector")
        return None
    readout = detector.sensitiveDetector(detector_name).readout()
    if not readout.isValid() or not readout.segmentation().isValid():
        print(f"WARNING: no readout segmentation for the subdetector {detector_name}")
        return None
    segmentation = readout.segmentation().segmentation()
    if segmentation.type() != segmentation_type:
        print(f"WARNING: the readout {readout.name()} of the subdetector {detector_name} has a segmentation of type "
              f"{segmentation.type()}, not {segmentation_type}")
        return None
    parameters = {}
    for parameter in segmentation.parameters():
        # (typedValue: the value with full precision, value() is rounded to 6 digits)
        value = parameter.typedValue()
        parameters[str(parameter.name())] = value if isinstance(value, (int, float, str)) else list(value)
    print(f"Readout {readout.name()} of the subdetector {detector_name}: {segmentation_type}")
    return parameters


def add_segmentation(prefix, parameters, keys):
    """add the parameters of a readout segmentation: keys is a list of (key suffix, parameter, unit), with unit None
    for the parameters without units"""
    for suffix, name, unit in keys:
        key = prefix + suffix
        if parameters is None or name not in parameters:
            missing.append(key)
            continue
        value = parameters[name]
        if unit is not None:
            scale = evaluate(unit)
            value = [x / scale for x in value] if isinstance(value, list) else value / scale
        numbers[key] = value


# magnetic field
add_constants([("solenoid_field_T", "SolenoidField", "tesla", float),
               ("solenoid_return_field_T", "SolenoidReturnField", "tesla", float)])

# ECAL barrel: segmentation and half length
parameters = segmentation_parameters("ECalBarrel", "FCCSWGridModuleThetaMerged_k4geo")
if parameters is not None:
    numbers["grid_size_theta"] = parameters["grid_size_theta"]
    numbers["offset_theta"] = parameters["offset_theta"]
    merged_cells_theta = parameters["mergedCells_Theta"]
    merged_modules = parameters["mergedModules"]
    numbers["ecal_barrel_merged_cells_theta"] = merged_cells_theta
    numbers["ecal_barrel_merged_modules"] = merged_modules
    # for the noise: the strip layer (the one without merging in theta), and the merging in theta of the other layers
    # and in modules of all the layers, the same for all of them
    if merged_cells_theta.count(1) == 1:
        numbers["stripLayer"] = merged_cells_theta.index(1)
        others = set(x for i, x in enumerate(merged_cells_theta) if i != numbers["stripLayer"])
        if len(others) == 1:
            numbers["theta_merging"] = others.pop()
    if len(set(merged_modules)) == 1:
        numbers["module_merging"] = merged_modules[0]
add_constants([("ecal_barrel_zmax_mm", "BarECal_dz", "mm", float)])

# ECAL endcap: extent, numbers of bins in rho and z, angle of the blades and number of unit cells (blades) of each
# wheel, segmentation
add_constants([("ecal_endcap_rmin_mm", "EMEC_inner_radius", "mm", float),
               ("ecal_endcap_rmax_mm", "EMEC_outer_radius", "mm", float),
               ("ecal_endcap_zmin_mm", "EMEC_min_z", "mm", float),
               ("ecal_endcap_zmax_mm", "EMEC_max_z", "mm", float)])
try:
    n_wheels = int(round(evaluate("EMECnWheels")))
    numbers["ecal_endcap_n_rho_bins"] = [int(round(evaluate(f"EMECNumReadoutRhoLayersWheel{i + 1}")))
                                         for i in range(n_wheels)]
    numbers["ecal_endcap_n_z_bins"] = [int(round(evaluate(f"EMECNumReadoutZLayersWheel{i + 1}")))
                                       for i in range(n_wheels)]
except Exception:
    missing.extend(["ecal_endcap_n_rho_bins", "ecal_endcap_n_z_bins"])
try:
    n_wheels = int(round(evaluate("EMECnWheels")))
    numbers["ecal_endcap_blade_angle_deg"] = [evaluate(f"EMECBladeAngle{i + 1}", "deg") for i in range(n_wheels)]
    numbers["ecal_endcap_n_unit_cells"] = [int(round(evaluate(f"EMECnUnitCells{i + 1}"))) for i in range(n_wheels)]
except Exception:
    missing.extend(["ecal_endcap_blade_angle_deg", "ecal_endcap_n_unit_cells"])
add_segmentation("ecal_endcap_", segmentation_parameters("EMEC_turbine", "FCCSWEndcapTurbine_k4geo"),
                 [("offset_rho_mm", "offset_rho", "mm"), ("grid_size_rho_mm", "grid_size_rho", "mm"),
                  ("offset_z_mm", "offset_z", "mm"), ("grid_size_z_mm", "grid_size_z", "mm"),
                  ("merged_modules", "mergedModules", None)])

# HCAL barrel and endcap: segmentation (sections in z, layers, bins in theta and phi)
hcal_keys = [("offset_r_mm", "offset_r", "mm"), ("offset_z_mm", "offset_z", "mm"), ("width_z_mm", "width_z", "mm"),
             ("num_layers", "numLayers", None), ("dr_layer_mm", "dRlayer", "mm"),
             ("grid_size_theta", "grid_size_theta", None), ("offset_theta", "offset_theta", None),
             ("phi_bins", "phi_bins", None), ("offset_phi", "offset_phi", None)]
add_segmentation("hcal_barrel_", segmentation_parameters("HCalBarrel", "FCCSWHCalPhiTheta_k4geo"), hcal_keys)
add_segmentation("hcal_endcap_", segmentation_parameters("HCalThreePartsEndcap", "FCCSWHCalPhiTheta_k4geo"), hcal_keys)

# muon tagger: layers, extent, segmentation (the same in the barrel and in the endcaps)
add_constants([("muon_barrel_n_layers", "MuonTaggerBarrelLayers", "1", int),
               ("muon_endcap_n_layers", "MuonTaggerEndcapLayers", "1", int),
               ("muon_barrel_rmin_mm", "MuonTagger_inner_radius", "mm", float),
               ("muon_barrel_rmax_mm", "MuonTagger_outer_radius", "mm", float),
               ("muon_barrel_zmax_mm", "MuonTagger_half_length", "mm", float),
               ("muon_endcap_rmin_mm", "MuonTaggerEndcap_inner_radius", "mm", float),
               ("muon_endcap_rmax_mm", "MuonTaggerEndcap_outer_radius", "mm", float),
               ("muon_endcap_zmin_mm", "MuonTaggerEndcap_min_z", "mm", float),
               ("muon_endcap_zmax_mm", "MuonTaggerEndcap_max_z", "mm", float)])
add_segmentation("muon_", segmentation_parameters("MuonTaggerBarrel", "FCCSWGridPhiTheta_k4geo"),
                 [("grid_size_theta", "grid_size_theta", None), ("offset_theta", "offset_theta", None),
                  ("phi_bins", "phi_bins", None), ("offset_phi", "offset_phi", None)])

# ---------------------------------------------------------------------------------------------------------------------
# lengths of the layers of the ECAL barrel along the electrode: from its compact file
# ---------------------------------------------------------------------------------------------------------------------


def find_detector_xml(compact_file, detector_name):
    """the file describing a subdetector, among the compact file and the files that it includes"""
    to_read = [compact_file]
    read = set()
    while to_read:
        xml_file = os.path.normpath(to_read.pop(0))
        if xml_file in read or not os.path.isfile(xml_file):
            continue
        read.add(xml_file)
        root = ET.parse(xml_file).getroot()
        if any(d.get('name') == detector_name for d in root.iter('detector')):
            return xml_file
        for include in root.iter('include'):
            ref = include.get('ref')
            if ref and ref.endswith('.xml'):
                to_read.append(os.path.join(os.path.dirname(xml_file), ref))
    return None


ecal_barrel_xml = args.ecal_barrel_xml if args.ecal_barrel_xml else find_detector_xml(compact, "ECalBarrel")
if ecal_barrel_xml is None:
    print("WARNING: compact file of the ECAL barrel not found, give it with --ecal-barrel-xml")
else:
    print("Reading the lengths of the layers of the ECAL barrel from", ecal_barrel_xml)
    root = ET.parse(ecal_barrel_xml).getroot()
    ecal_barrel = [d for d in root.iter('detector') if d.get('name') == "ECalBarrel"]
    layers = ecal_barrel[0].findall(".//layers") if ecal_barrel else root.findall(".//layers")
    if len(layers) == 1:
        lengths = []
        for layer in layers[0].findall(".//layer"):
            # the thickness and the number of repetitions are expressions of the compact files
            lengths.extend([evaluate(layer.get('thickness'), "mm")] * int(round(evaluate(layer.get('repeat', '1')))))
        numbers["readoutLayerParallelLengths"] = lengths
        numbers["total_electrode_length_mm"] = sum(lengths)
    else:
        print("WARNING: no unique <layers> element in", ecal_barrel_xml)

# ---------------------------------------------------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------------------------------------------------
missing_noise = [key for key in noise_parameters if key not in numbers]
missing = sorted(set(missing) - set(missing_noise))
if missing:
    print("WARNING: numbers not found (not used by the noise scripts):", missing)
if missing_noise:
    print("ERROR: numbers needed by the noise scripts not found in input files:", missing_noise)
    sys.exit(1)
print("SUCCESS: all the numbers needed by the noise scripts found in input files")

numbers["_units"] = "lengths in mm, angles in rad (in deg for the keys ending in _deg), magnetic fields in T"
output = args.output if args.output else numbers["detector"] + ".constants.json"


def rounded(value):
    """the value with the floats rounded to 12 significant digits (e.g. 52.0989 instead of 52.09889999999999)"""
    if isinstance(value, list):
        return [rounded(x) for x in value]
    return float(f"{value:.12g}") if isinstance(value, float) else value


# one line per key, with the arrays on one line
with open(output, 'w') as file:
    file.write("{\n" + ",\n".join(f"  {json.dumps(key)}: {json.dumps(rounded(numbers[key]))}"
                                   for key in sorted(numbers)) + "\n}\n")
print("File " + output + " written")
