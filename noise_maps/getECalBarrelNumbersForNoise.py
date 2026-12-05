# retrieve detector geometry numbers for calculation of noise
#
# execute script with
# python getECalBarrelNumbersForNoise.py [--log LOG] [--xml XML] [--output JSON]
#
# geometry info is retrieved from log of simulation (the numbers of the geometry actually built, e.g. the number of
# planes calculated from the other parameters), while segmentation info and the lengths of the layers along the
# electrode are from the xml file (they are not printed by the detector constructor)
# in principle everything could be extracted from the xml file but its complicated because there are formulae
# and units that should be properly parsed and evaluated..
#
# the log of the simulation is obtained with a dry run of ddsim (0 events), e.g.
# ddsim --numberOfEvents 0 --enableGun --compactFile $K4GEO/FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml --runType run > log/dryRunForNoise.log 2>&1
#
# the numbers are saved in a json file, to be passed to create_capacitance_file_ecalbarrel.py with --geometry

import argparse
import json
import os
import re
import xml.etree.ElementTree as ET

k4geopath = os.environ.get("K4GEO", "")
parser = argparse.ArgumentParser(description="Extract the ECAL barrel numbers needed for the calculation of the noise")
parser.add_argument("--log", default="log/dryRunForNoise.log", help="log of a dry run of ddsim (default: %(default)s)")
parser.add_argument("--xml", default=k4geopath + "/FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ECalBarrel_thetamodulemerged.xml",
                    help="compact file of the ECAL barrel (default: %(default)s)")
parser.add_argument("--output", default="ecalBarrelNumbersForNoise.json", help="output json file (default: %(default)s)")
args = parser.parse_args()

sim_log_path = args.log
ecalbarrel_xml_path = args.xml

# Initialize an empty dictionary to store the extracted numbers
extracted_numbers = {}

parameters_to_read = ["ecal_active_rmin_mm",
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

# Detector geometry: from the log file of the simulation
print("Reading geometry parameters from", sim_log_path)
active_elements = False
with open(sim_log_path, 'r') as file:
    for line in file:
        # the first xml file processed is the compact file of the detector (e.g. ALLEGRO_o1_v03.xml): its name is the
        # name of the detector, used to find its reconstruction in FCC-config (sampling fractions)
        if "Processing XML file:" in line and "detector" not in extracted_numbers:
            match = re.search(r'Processing XML file:\s*(?:file:)?(\S+\.xml)', line)
            if match:
                extracted_numbers["compact_file"] = match.group(1)
                extracted_numbers["detector"] = os.path.splitext(os.path.basename(match.group(1)))[0]

        # name of the detector constructor in the log (older versions: createECalBarrelInclined)
        if not ("ECalBarrel_NobleLiquid_InclinedTrapezoids" in line or "createECalBarrelInclined" in line):
            continue

        # active material (LAr, LKr): the first "material =" line after "Active elements:"
        if "Active elements:" in line:
            active_elements = True
        elif active_elements and "material =" in line and "active_material" not in extracted_numbers:
            match = re.search(r'material =\s*(\S+)', line)
            if match:
                extracted_numbers["active_material"] = match.group(1)

        # Use regex to match the numbers in each relevant line
        if "ECAL calorimeter volume rmin (cm)" in line:
            match = re.search(r'rmin \(cm\) =\s+([\d.]+)', line)
            if match:
                extracted_numbers["ecal_active_rmin_mm"] = float(match.group(1)) * 10.0

        if "ECAL thickness of calorimeter (cm)" in line:
            match = re.search(r'thickness of calorimeter \(cm\) =\s+([\d.]+)', line)
            if match:
                extracted_numbers["ecal_active_thickness_mm"] = float(match.group(1)) * 10.0

        # the thickness of the absorber at the inner radius (older versions: constant thickness)
        if "total thickness of absorber" in line:
            match = re.search(r'total thickness of absorber(?: at inner radius)? \(cm\) =\s+([\d.]+)', line)
            if match:
                extracted_numbers["absorber_thickness_mm"] = float(match.group(1)) * 10.0

        if "thickness of readout planes" in line:
            match = re.search(r'thickness of readout planes \(cm\) =\s+([\d.]+)', line)
            if match:
                extracted_numbers["pcb_thickness_mm"] = float(match.group(1)) * 10.0

        if "rotation angle (radians)" in line:
            match = re.search(r'\(degrees\) =\s+([\d.]+)', line)
            if match:
                extracted_numbers["electrode_inclination_deg"] = float(match.group(1))

        if "number of planes (calculated)" in line:
            match = re.search(r'number of planes \(calculated\) =\s+(\d+)', line)
            if match:
                extracted_numbers["Nplanes"] = int(match.group(1))


# Detector segmentation: from xml file
print("Reading segmentation parameters from", ecalbarrel_xml_path)
tree = ET.parse(ecalbarrel_xml_path)
root = tree.getroot()

# Find the <readout> element with name="ECalBarrelModuleThetaMerged"
merged_modules = []
merged_cells_theta = []
for readout in root.findall('.//readout'):
    if readout.get('name') == 'ECalBarrelModuleThetaMerged':
        segmentation = readout.find('segmentation')
        if segmentation is not None:
            # Extract mergedCells_Theta as a list of integers
            merged_cells_theta = list(map(int, segmentation.get('mergedCells_Theta').split()))

            # Extract mergedModules as a list of integers
            merged_modules = list(map(int, segmentation.get('mergedModules').split()))

            # Extract grid_size_theta and offset_theta as floating-point numbers
            # (grid_size_theta can be a formula, e.g. "0.009817477/4")
            extracted_numbers["grid_size_theta"] = eval(segmentation.get('grid_size_theta'), {"__builtins__": {}})
            extracted_numbers["offset_theta"] = float(segmentation.get('offset_theta'))

# Find the position of the element equal to 1
extracted_numbers["stripLayer"] = merged_cells_theta.index(1)

# Create a new list excluding the element equal to 1
other_elements = [x for i, x in enumerate(merged_cells_theta) if i != extracted_numbers["stripLayer"]]

# Check if all other elements are equal to each other
all_elements_equal = len(set(other_elements)) == 1
assert(all_elements_equal)

# Get the common value of the other elements if they are equal
extracted_numbers["theta_merging"] = other_elements[0] if all_elements_equal else None

all_elements_equal = len(set(merged_modules)) == 1
assert(all_elements_equal)

extracted_numbers["module_merging"] = merged_modules[0] if all_elements_equal else None


# Inclination angle and number of planes, if not found in the log (older versions of the detector constructor)
for constant in root.findall(".//constant"):
    if constant.get('name') == 'InclinationAngle' and "electrode_inclination_deg" not in extracted_numbers:
        value_attr = constant.get('value')
        # Use a regular expression to extract the number before "*degree"
        match = re.match(r'([\d.]+)\*degree', value_attr)
        if match:
            extracted_numbers["electrode_inclination_deg"] = float(match.group(1))
    if constant.get('name') == 'ECalBarrelNumPlanes' and "Nplanes" not in extracted_numbers:
        extracted_numbers["Nplanes"] = int(constant.get('value'))


# Extract electrode length vs layer
# List to store the final thicknesses
thicknesses = []
layers = root.findall(".//layers")
assert(len(layers) == 1)
layers = layers[0].findall(".//layer")
for layer in layers:
    thickness_str = layer.get('thickness')
    repeat = int(layer.get('repeat', 1))  # Get repeat attribute, default to 1 if missing

    # Extract the numerical part and the unit (*cm or *mm)
    if '*cm' in thickness_str:
        thickness_value = float(thickness_str.replace('*cm', '')) * 10  # Convert cm to mm
    elif '*mm' in thickness_str:
        thickness_value = float(thickness_str.replace('*mm', ''))  # Already in mm

    # Add the thickness repeated by the number of times specified in "repeat"
    thicknesses.extend([thickness_value] * repeat)

extracted_numbers["readoutLayerParallelLengths"] = thicknesses
extracted_numbers["total_electrode_length_mm"] = sum(extracted_numbers["readoutLayerParallelLengths"])


# Output the extracted values
print("Extracted numbers:", extracted_numbers)

missing = [item for item in parameters_to_read if item not in extracted_numbers]
if missing:
    print("ERROR: parameters not found in input files:", missing)
    exit(1)
else:
    print("SUCCESS: all parameters found in input files")

# Save the numbers in a json file, read by create_capacitance_file_ecalbarrel.py --geometry
with open(args.output, 'w') as file:
    json.dump(extracted_numbers, file, indent=2)

print("File " + args.output + " written")
