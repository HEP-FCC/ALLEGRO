# calculate and save histograms of capacitance per source vs theta
# output is saved in ROOT file with given filename
#
# execute script with
# python create_capacitance_file_ecalbarrel.py [--geometry ecalBarrelNumbersForNoise.json]
#
# the geometry and segmentation numbers written below are those of ALLEGRO_o1_v03; with --geometry they are
# replaced by those of the current geometry, extracted with getECalBarrelNumbersForNoise.py
#
# Update 2025 (J. Pekkanen): PCB dimensions of the CERN PCBv2, capacitance per length of the shields and of the
# signal traces measured on PCBv2, number of shields per pad fixed, dielectric between signal pad and absorber
# taken into account in the detector capacitance
#
# Update December 2026 (G. Marchiori), with respect to create_capacitance_file_theta_update2025.py:
# - geometry and segmentation of the simulated detector, from a dry run of ddsim and from the compact file
#   (getECalBarrelNumbersForNoise.py, --geometry), so that the noise corresponds to the simulated cells
# - lengths of the layers along the electrode from k4geo, used directly (before: PCBv2 cell lengths converted to
#   radial lengths with sin(inclination) and back with inclinedTotal/activeTotal, giving lengths 8.7% too long)
# - signal trace lengths: the trace of a layer runs over the layers behind it (extraction from the back), starting
#   traceOffset = 6 mm inside its cell (before: the cumulative lengths from the front, reversed)
# - thickness of the PCB from the simulation (1.2 mm): the thicknesses of its layers (1.31 mm in total for PCBv2)
#   are scaled to it, with a warning
# - trace capacitance: 0.15 pF/mm per trace, measured by Zuchen Huang on the latest prototype for the ALLEGRO paper
#   (before: 0.1868 pF/mm), multiplied by the number of merged modules, i.e. one trace per electrode (before:
#   nmultTrace = 2, not understood)
# - shield capacitance: unchanged (2 x 0.1149 pF/mm, one signal-pad-plus-shield layer on each side of the
#   electrode), comments clarified
# - shield capacitance of the strips: the line of layer 0 runs below one of the theta_merging strips of a tower, and
#   each strip gets the average, i.e. 1/theta_merging of its capacitance (as suggested by N. Morange)
# - output files without "_theta_update2025" in their names

from ROOT import TH1F, TF1, TF2, TCanvas, TLegend, TFile, gStyle, gROOT
from math import ceil, sin, cos, log, tan, pi, sqrt, asin, degrees
import argparse
import sys
import json
import os

## style settings
gROOT.SetBatch(True)
gStyle.SetPadTickY(1)
gStyle.SetOptStat(0)

## CLI
parser = argparse.ArgumentParser(description="Calculate the capacitances of the cells of the ECAL barrel vs theta")
parser.add_argument("--geometry", help="json file with the geometry numbers (from getECalBarrelNumbersForNoise.py)")
parser.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=True,
                    help="print the inputs of the calculation and the capacitances at theta = 90 degrees (default: on)")
parser.add_argument("--debug", action="store_true", help="print also the numbers of each theta bin")
args = parser.parse_args()
debug = args.debug
verbose = args.verbose

## settings

# output file
filename = "capacitances_perSource_ecalbarrel.root"

# Detector - default values, possibly overridden by values in json file passed as argument
ecal_active_rmin_mm = 2172.8  # ECAL calorimeter volume rmin (cm) * 10 -> mm
Nplanes = 1536  # Number of modules
electrode_inclination_deg = 50.18  # rotation angle (degrees)
absorber_thickness_mm = 2.0  # total thickness of absorber (cm) * 10 -> mm
ecal_active_thickness_mm = 405.5  # ECAL thickness of calorimeter (cm) * 10 -> mm [IN PRINCIPLE NOT NEEDED]
pcb_thickness_mm = 1.2  # thickness of readout planes (cm) * 10 -> mm

# Segmentation (ECalBarrel_thetamodulemerged.xml) - default values, possibly overridden by values in json file passed as argument
readoutLayerParallelLengths = [23.3596, 47.5685, 48.9843, 50.4000, 52.0989, 53.6562, 55.4966, 57.3371, 59.4607, 61.5843, 63.9910]  # length of each layer along the electrode direction
grid_size_theta = 0.00245436925  # grid_size_theta
offset_theta = 0.5902785  # offset_theta
stripLayer = 1  # layer containing the strips (the position of the mergedCells_Theta vector containing "1"
theta_merging = 4  # in mergedCells_Theta, all other positions should be filled with 4
module_merging = 2  # in mergedModules, all elements should be equal to 2
active_material = "LAr"  # active material of the calorimeter (LAr or LKr)

# Numbers of the current geometry, extracted with getECalBarrelNumbersForNoise.py
if args.geometry:
    print("Reading geometry parameters from", args.geometry)
    with open(args.geometry) as f:
        geometry = json.load(f)
    ecal_active_rmin_mm = geometry["ecal_active_rmin_mm"]
    Nplanes = geometry["Nplanes"]
    electrode_inclination_deg = geometry["electrode_inclination_deg"]
    absorber_thickness_mm = geometry["absorber_thickness_mm"]
    ecal_active_thickness_mm = geometry["ecal_active_thickness_mm"]
    pcb_thickness_mm = geometry["pcb_thickness_mm"]
    readoutLayerParallelLengths = geometry["readoutLayerParallelLengths"]
    grid_size_theta = geometry["grid_size_theta"]
    offset_theta = geometry["offset_theta"]
    stripLayer = geometry["stripLayer"]
    theta_merging = geometry["theta_merging"]
    module_merging = geometry["module_merging"]
    active_material = geometry.get("active_material", active_material)

angle = electrode_inclination_deg / 180. * pi  # inclination angle in radians
numLayers = len(readoutLayerParallelLengths)  # Number of longitudinal layers
total_electrode_length_mm = sum(readoutLayerParallelLengths)  # length of the electrode: sum of those of the layers
minTheta = offset_theta - grid_size_theta / 2.  # min theta of calorimeter: offset_theta - grid_size_theta/2
maxTheta = pi - minTheta  # max theta
numTheta = int(ceil((maxTheta - minTheta) / grid_size_theta))  # number of cells in theta
nMergedThetaCells = [theta_merging]*numLayers
nMergedThetaCells[stripLayer] = 1
nMergedModules = [module_merging]*numLayers

# the numbers of the simulated geometry used in the calculation
if verbose:
    print()
    print("Geometry of the ECAL barrel (%s):" % (args.geometry if args.geometry else "ALLEGRO_o1_v03, written in the script"))
    print("  rmin = %f mm" % ecal_active_rmin_mm)
    print("  thickness of the calorimeter (activeTotal) = %f mm" % ecal_active_thickness_mm)
    print("  number of planes =", Nplanes)
    print("  inclination of the electrodes = %f deg" % electrode_inclination_deg)
    print("  thickness of the absorber = %f mm" % absorber_thickness_mm)
    print("  thickness of the PCB = %f mm" % pcb_thickness_mm)
    print("  number of layers =", numLayers)
    print("  lengths of the layers along the electrode (mm) =", [round(length, 4) for length in readoutLayerParallelLengths])
    print("  total length of the electrode = %f mm" % total_electrode_length_mm)
    print("  theta: grid size = %f, offset = %f -> minTheta = %f, maxTheta = %f, numTheta = %d"
          % (grid_size_theta, offset_theta, minTheta, maxTheta, numTheta))
    print("  strip layer =", stripLayer)
    print("  merged cells in theta =", nMergedThetaCells)
    print("  merged modules =", nMergedModules)
    print("  active material =", active_material)
    print()

# PCB: traces
# the signals are extracted from the back of the PCB: the traces running over the signal pads of a layer are those
# of the cells of the layers in front of it, i.e. one per layer, except for the strip layer which has theta_merging
# cells (strips) per cell of the other layers. E.g. with 4 strips in layer 1: layer 0: 0 traces, strip layer 1: 1,
# layer i > 1: i - 1 + 4 = i + 3
tracesPerLayer = [i for i in range(numLayers)]
for i in range(stripLayer+1, numLayers):
    tracesPerLayer[i] += theta_merging - 1

# PCB: dimensions [mm] (CERN PCBv2; the previous ones were mainly from the Paris PCBv3)
# distance between HV plate and signal pad (HHV)
# distance from signal trace to shield (HS) - from impedance vs. trace width vs. distance to ground layer 2D plot (Z = 50 Ohm)
# trace thickness (T), all copper layers except the shield - min value
# shield thickness (TSH)
# trace width (W) - min value
# shield width (WS)
# distance from shield to pad (HM)
# http://www.analog.com/media/en/training-seminars/design-handbooks/Basic-Linear-Design/Chapter12.pdf, page 40
#  -- HV ---------------  t     (Cu)
#     dielectric          hhv   0.1 mm
#  -- signal pad -------  t                     side 1
#     dielectric          hm    0.3 mm
#  -- shield -----------  tsh   0.0175 mm
#     dielectric          hs    0.15 mm
#  -- traces -----------  t                     (in the middle, width w)
#     dielectric          hs
#  -- shield -----------  tsh                   (strips, width ws)
#     dielectric          hm
#  -- signal pad -------  t                     side 2
#     dielectric          hhv
#  -- HV ---------------  t
hhv = 0.1
hs = 0.15
t = 0.035
tsh = 0.0175  # the shields are thinner in PCBv2
w = 0.09
ws = 0.180
hm = 0.3
pcbThickness = 5 * t + 2 * tsh + 2 * hhv + 2 * hs + 2 * hm  # mm
# The noise must correspond to the simulated detector: if the total thickness of the layers above (1.31 mm for PCBv2)
# differs from that of the readout planes in the simulation (1.2 mm in ALLEGRO_o1_v03), all the layers are rescaled
# so that the thickness of the PCB, and hence the LAr gap, are those of the simulation.
if abs(pcbThickness - pcb_thickness_mm) > 1e-6:
    pcbScale = pcb_thickness_mm / pcbThickness
    print(f"WARNING: thickness of the PCB from its layers ({pcbThickness:.4f} mm) differs from that in the simulation "
          f"({pcb_thickness_mm} mm): the thicknesses of the layers of the PCB are scaled by {pcbScale:.4f}\n")
    hhv *= pcbScale
    hs *= pcbScale
    t *= pcbScale
    tsh *= pcbScale
    hm *= pcbScale
    pcbThickness = 5 * t + 2 * tsh + 2 * hhv + 2 * hs + 2 * hm

# constants:
#
# signal trace
epsilonR = 4.8  # PCB (CERN PCBs)
#
# conversion factor: 1 inch = 25.4 mm
inch2mm = 25.4
#
# capa per length of the shields (pF/mm), measured on PCBv2 (T3 cell 14) for one side of the electrode, multiplied by
# two because each electrode has two signal-pad-plus-shield layers, one on each side (facing the two LAr gaps); the two
# merged electrodes of a cell are counted by nMergedModules (before: 0.123 pF/mm from Maxwell simulations, also for one
# side, but not multiplied by two)
capa_per_mm = [0.1149 * 2] * numLayers
#
# fraction of the traces of the layers in front of a cell that run below it, on average: in the layers whose cells are
# merged in theta like the towers, all of them; in the strip layer, where a tower has theta_merging strips, the line of
# layer 0 runs below only one of them, and each strip gets the average, 1/theta_merging of its shield capacitance (as
# suggested by N. Morange, instead of all of it for the strip below which the line runs and none for the others)
shieldFraction = [nMergedThetaCells[i] / theta_merging for i in range(numLayers)]
#
# capa per length of a signal trace (pF/mm), measured by Zuchen Huang on the latest prototype for the ALLEGRO paper
# (fig. 14)
stripLineCapaDensity = 0.15
# (before: 0.1868 pF/mm, measured on PCBv2, T3 cell 1)
# stripLineCapaDensity = 0.1868
#
# The signal trace of a cell does not start exactly at the outer edge of its signal pad (the edge towards the back of
# the electrode, where the signals are extracted), but inside the cell, about 6 mm from that edge (J. Pekkanen, PCBv2):
# its length is the sum of the lengths of the layers behind the cell plus this offset (mm)
traceOffset = 6.0
#
# multiplicative factors
# for the trace: none, but the capacitance is multiplied by the number of merged modules (one trace per electrode)
# for the shield, the extra factor 2 (two signal pad / shield capa) is already accounted for in capa_per_mm
nmultShield = 1
#
# dielectric constants
# relative dielectric constant of the active material:
# - LAr: 1.5 at 88 K, the value used so far (measurements of the liquefied noble gases: R. L. Amey and R. H. Cole,
#   J. Chem. Phys. 40 (1964) 146)
# - LKr: 1.7, as used for the NA48 liquid krypton calorimeter (footnote on the properties of liquid krypton in
#   NA48 collaboration, "Space charge in ionization detectors and the NA48 calorimeter", arXiv:hep-ex/9909025)
epsilonRMedium = {"LAr": 1.5, "LKr": 1.7}
if active_material not in epsilonRMedium:
    sys.exit(f"ERROR: unknown active material {active_material}: dielectric constant not known (known: {list(epsilonRMedium)})")
epsilonRActive = epsilonRMedium[active_material]
epsilon0 = 8.854 / 1000.  # pF/mm

## capacitance calculation
rmin = ecal_active_rmin_mm
activeTotal = ecal_active_thickness_mm
passiveThickness = absorber_thickness_mm
deltaTheta = grid_size_theta
if verbose:
    print("Other inputs of the calculation (PCB, measured capacitances):")
    print("  thickness of the PCB from its layers (after the scaling, if any): %f mm" % pcbThickness)
    print("  traces per layer =", tracesPerLayer)
    print("  capacitance per length of the shields (capa_per_mm, pF/mm) =", capa_per_mm)
    # in a layer whose cells are not merged in theta (the strips), several cells correspond to one cell of the other
    # layers, and the traces of the layers in front run below only some of them (one trace below each)
    for i in range(numLayers):
        nCells = theta_merging // nMergedThetaCells[i]
        if nCells > 1 and tracesPerLayer[i] > 0:
            print(f"    layer {i}: the {tracesPerLayer[i]} trace(s) run below only {min(tracesPerLayer[i], nCells)} of the "
                  f"{nCells} cells corresponding to one cell of the other layers: each cell gets the average shield "
                  f"capacitance (fraction {shieldFraction[i]:.2f})")
    print("  relative dielectric constant of the active material (%s) = %.2f" % (active_material, epsilonRActive))
    print("  capacitance per length of a signal trace = %f pF/mm" % stripLineCapaDensity)
    print("  offset of the signal traces = %f mm (they start inside their cell, at this distance from its outer edge)"
          % traceOffset)
    print()

# Fill the layer length, trace length, etc
real_radial_separation = [rmin]
real_radial_depth = []
inclinations_wrt_radial_dir_at_middleRadialDepth = []
trace_length = []
current_electrode_length = 0

# first pass to get the real radial separation, inclination at the middle of the layer
for idx in range(numLayers):
    # in the xml geo the layers are defined by their length parallel to the electrode
    # (constant radial depths would not give constant parallel lengths, and vice versa)
    parallel_length = readoutLayerParallelLengths[idx]

    # sqrt(r**2+(L1+i*L2)**2+2*r*(L1+i*L2)*cos(alpha)) where L1 = 2.68, L2=12.09, r=192, alpha=50)
    current_electrode_length += parallel_length
    real_radial_separation.append(sqrt(rmin * rmin + current_electrode_length * current_electrode_length + 2 * rmin * current_electrode_length * cos(angle)))
    real_radial_depth.append(real_radial_separation[idx + 1] - real_radial_separation[idx])
    # treating the fact that radial angle decreases when radial depth increase
    # angle comprise by lines from  1) Interaction point to inner right edge of a cell, 2) Interaction point to outer left edge of the considered cell (useful to get the plate angle with radial direction that changes with increasing R)
    # based on scalene triangle sine law A/sin(a) = B/sin(b) = C/sin(c) (outer left edge aligned on the Y axis)
    inclinations_wrt_radial_dir_at_middleRadialDepth.append(asin(rmin * sin(angle) / (real_radial_separation[idx] + ((real_radial_separation[idx + 1] - real_radial_separation[idx]) / 2))))

# second pass to get trace lengths: the signals are extracted from the back of the PCB, so the trace of a layer
# runs over all the layers behind it, starting traceOffset inside the cell
for idx in range(numLayers):
    trace_length.append(sum(readoutLayerParallelLengths[idx + 1:]) + traceOffset)

if verbose:
    # layers numbered from 0, as in the cell IDs
    print("Layers (lengths along the electrode, radii, inclination of the electrode w.r.t. the radial direction at the")
    print("middle of the layer, signal traces):")
    print("  layer   length   r inner   r outer   radial depth   inclination   trace length   traces below")
    print("           [mm]      [mm]      [mm]        [mm]          [deg]          [mm]          the cell")
    for i in range(numLayers):
        print("  %5d  %7.2f  %8.1f  %8.1f     %7.2f        %6.2f        %7.2f        %5d"
              % (i, readoutLayerParallelLengths[i], real_radial_separation[i], real_radial_separation[i + 1],
                 real_radial_depth[i], degrees(inclinations_wrt_radial_dir_at_middleRadialDepth[i]), trace_length[i],
                 tracesPerLayer[i]))
    print()

## plots
cImpedance = TCanvas("cImpedance", "", 600, 800)
cImpedance.Divide(1, 2)
cImpedance.cd(1)
fImpedance = TF2("fImpedance", "60/sqrt([0])*log(1.9*(2*x+[1])/(0.8*y+[1]))", 0.04, 0.2, 0.04, 0.2)
fImpedance.SetTitle("Impedance vs trace width and distance to ground")
fImpedance.SetParameters(epsilonR, t)
fImpedance.Draw("colz")
fImpedance.GetXaxis().SetTitle("Distance to ground [mm]")
fImpedance.GetYaxis().SetTitle("Trace width [mm]")
cImpedance.cd(2)
fImpedance1D = TF1("fImpedance1D", "60/sqrt([0])*log(1.9*(2*x+[1])/(0.8*[2]+[1]))", 0.04, 0.2)
fImpedance1D.SetTitle("Impedance vs distance to ground")
fImpedance1D.SetParameters(epsilonR, t, w)
fImpedance1D.Draw()
fImpedance1D.GetXaxis().SetTitle("Distance to ground [mm]")
fImpedance1D.GetYaxis().SetTitle("Impedance [#Omega]")

# prepare the TH1
hCapTrace = []
hCapShield = []
hCapDetector = []
line_color_number = 1
line_style_number = 1
for i in range(0, numLayers):
    if line_color_number == 8:
        line_color_number = 22
    if line_style_number == 8:
        line_style_number = 1

    # traces
    hCapTrace.append(TH1F())
    hCapTrace[i].SetBins(numTheta, minTheta, maxTheta)
    hCapTrace[i].SetLineColor(line_color_number)
    hCapTrace[i].SetLineStyle(line_style_number)
    hCapTrace[i].SetLineWidth(2)
    hCapTrace[i].SetTitle("Stripline capacitance; #theta; Capacitance [pF]")
    hCapTrace[i].SetName("hCapacitance_traces"+str(i))

    # shields
    hCapShield.append(TH1F())
    hCapShield[i].SetBins(numTheta, minTheta, maxTheta)
    hCapShield[i].SetLineColor(line_color_number)
    hCapShield[i].SetLineStyle(line_style_number)
    hCapShield[i].SetLineWidth(2)
    hCapShield[i].SetTitle("Signal pads - ground shields capacitance; #theta; Capacitance [pF]")
    hCapShield[i].SetName("hCapacitance_shields"+str(i))

    # area
    hCapDetector.append(TH1F())
    hCapDetector[i].SetBins(numTheta, minTheta, maxTheta)
    hCapDetector[i].SetLineColor(line_color_number)
    hCapDetector[i].SetLineStyle(line_style_number)
    hCapDetector[i].SetLineWidth(2)
    hCapDetector[i].SetTitle("Signal pad - absorber capacitance; #theta; Capacitance [pF]")
    hCapDetector[i].SetName("hCapacitance_detector"+str(i))
    if line_color_number > 8:
        line_color_number += 10
    else:
        line_color_number += 1
    line_style_number += 1

cTrace = TCanvas("cTrace", "", 600, 400)
cShield = TCanvas("cShield", "", 600, 400)
cDetector = TCanvas("cDetector", "", 600, 400)

legend = TLegend(0.1, 0.693, 0.8, 0.9)
legend.SetHeader("Longitudinal layers")
legend.SetNColumns(4)
capa_shield_max = 0
capa_det_max = 0
summary90 = []  # numbers at theta = 90 degrees, printed after the loop
for i in range(0, len(readoutLayerParallelLengths)):
    for index in range(0, numTheta):
        theta = minTheta + index * deltaTheta
        thetaNext = minTheta + (index + 1) * deltaTheta
        eta = -log(tan(theta / 2.0))
        deltaEta = abs(-log(tan((minTheta + (index + 1) * deltaTheta) / 2.0)) - eta)
        if (debug):
            print("theta = ", theta)
            print("eta = ", eta)
            print("delta eta = ", deltaEta)

        # take into account the inclination in theta
        traceLength = trace_length[i] / sin(theta)
        # print("Layer %d trace length %f"%(i+1, traceLength))
        # Trace capacitance (stripline)
        logStripline = log(3.1 * hs / (0.8 * w + t))
        # analytical formula (before 2025)
        # capacitanceTrace = 2 * 1 / inch2mm * 1.41 * epsilonR / logStripline * traceLength
        # from the measured capa per length (the assumptions of the analytical formula are not fulfilled): one trace per
        # electrode, i.e. per merged module
        capacitanceTrace = nMergedModules[i] * stripLineCapaDensity * traceLength
        hCapTrace[i].SetBinContent(index + 1, capacitanceTrace)

        # Shield capacitance (microstrip)
        cellLength = readoutLayerParallelLengths[i] / sin(theta)
        logMicrostrip = log(5.98 * hm / (0.8 * ws + t))
        # analytical formula (nmultShield = 2)
        # capacitanceShield = nmultShield * nMergedModules[i] * cellLength * tracesPerLayer[i] * 1 / inch2mm * 0.67 * (epsilonR + 1.41) / logMicrostrip
        # from measured capa per length (nmultShield = 1)
        # dont multiply by nMergedThetaCells:  the shield/pad capa is reasonably independent of the cell size and the fact that there is some merging
        # done for theta cells is already taken into account by the tracesPerLayer (and by shieldFraction for the strips)
        capacitanceShield = nmultShield * nMergedModules[i] * cellLength * tracesPerLayer[i] * capa_per_mm[i] * shieldFraction[i]
        if capacitanceShield > capa_shield_max:
            capa_shield_max = capacitanceShield
        hCapShield[i].SetBinContent(index + 1, capacitanceShield)

        # Detector area (C = epsilon*A/d)
        area = abs(real_radial_separation[i] * (1 / tan(thetaNext) - 1 / tan(theta)) + real_radial_separation[i + 1] * (1 / tan(thetaNext) - 1 / tan(theta))
                 ) / 2. * (real_radial_separation[i+1] - real_radial_separation[i])
        # get the cell size perpendicular to the plate direction from the cell size on the circle at given radius
        # and the inclination w.r.t. radial dir, then remove the PCB and lead thickness (no need for any factor
        # here because we are perpendicular to the PCB and lead plates) --> gives the LAr gap size perpendicular
        distance = (2 * pi * (real_radial_separation[i+1] + real_radial_separation[i]) / 2. / Nplanes * cos (inclinations_wrt_radial_dir_at_middleRadialDepth[i]) - pcbThickness - passiveThickness) / 2. # divided by two because two lar gap per cell
        distance += hhv  # the capa is between signal plate and absorber --> need to add distance between HV plate and signal pad
        distance += t  # the capa is between signal plate and absorber --> need to add distance between HV plate and signal pad
        if abs(theta - pi / 2.) < 1e-4:
            gap90 = distance
        # the signal pad and the absorber are separated by the LAr gap and by the dielectric between HV plate and signal pad (hhv):
        # two capacitors in series. Factor 2 is because there are 2 LAr gaps for each cell
        capacitanceDetector = nMergedModules[i] * nMergedThetaCells[i] * 2 * epsilon0 * epsilonRActive * epsilonR * area / ((distance - hhv) * epsilonR + hhv * epsilonRActive)
        hCapDetector[i].SetBinContent(index + 1, capacitanceDetector)
        if capacitanceDetector > capa_det_max:
            capa_det_max = capacitanceDetector
        if abs(theta - pi / 2.) < 1e-4:
            summary90.append((i, gap90, capacitanceTrace, capacitanceShield, capacitanceDetector))

    # Draw
    cTrace.cd()
    if i == 0:
        hCapTrace[i].Draw()
    else:
        hCapTrace[i].Draw("same")
    legend.AddEntry(hCapTrace[i], "layer %d" % (i + 1), "l")
    cShield.cd()
    if i == 0:
        hCapShield[i].Draw()
    else:
        hCapShield[i].Draw("same")
    cDetector.cd()
    if i == 0:
        hCapDetector[i].Draw()
    else:
        hCapDetector[i].Draw("same")

if verbose:
    print("Capacitances of the cells at theta = 90 degrees (gap: LAr gap perpendicular to the electrode + hhv + t; per")
    print("electrode: total divided by the number of merged modules):")
    print("  layer    gap     C trace   C shield   C detector   C total   C per electrode")
    print("           [mm]     [pF]       [pF]        [pF]        [pF]          [pF]")
    for i, gap, ctrace, cshield, cdetector in summary90:
        ctotal = ctrace + cshield + cdetector
        print("  %5d  %6.3f   %7.1f    %7.1f     %7.1f    %7.1f       %7.1f"
              % (i, gap, ctrace, cshield, cdetector, ctotal, ctotal / nMergedModules[i]))
    print()

maximum = capa_shield_max

plots = TFile(filename, "RECREATE")

for i in range(0, len(readoutLayerParallelLengths)):
    hCapTrace[i].SetMinimum(0)
    hCapTrace[i].SetMaximum(maximum * 1.8)
    hCapTrace[i].Write()
    hCapShield[i].SetMinimum(0)
    hCapShield[i].SetMaximum(capa_shield_max * 1.5)
    hCapShield[i].Write()
    hCapDetector[i].SetMinimum(0)
    hCapDetector[i].SetMaximum(capa_det_max * 1.5)
    hCapDetector[i].Write()

cTrace.cd()
legend.Draw()
cTrace.Update()
cTrace.Write()
cTrace.Print("capa_trace.png")
cTrace.Print("capa_trace.pdf")
cShield.cd()
legend.Draw()
cShield.Update()
cShield.Write()
cShield.Print("capa_shield.png")
cShield.Print("capa_shield.pdf")
cDetector.cd()
legend.Draw()
cDetector.Update()
cDetector.Write()
cDetector.Print("capa_detector.png")
cDetector.Print("capa_detector.pdf")

fImpedance.Write()
fImpedance1D.Write()
