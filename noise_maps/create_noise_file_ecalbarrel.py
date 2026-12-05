# uses the output of create_capacitance_file_ecalbarrel.py to create
# a TFile with noise vs theta for the different layers.
# The noise is derived based on https://indico.in2p3.fr/event/37608/contributions/165205/ slide 14
# (before 2025: https://indico.cern.ch/event/1066234/contributions/4708987/attachments/2387716/4080914/20220209_Brieuc_Francois_Noble_Liquid_Calorimetry_forFCCee_FCCworkshop2022.pdf#page=7)

# execute script with
# python create_noise_file_ecalbarrel.py

# the input file name is configured with capa_filename
# noise and capacitances per layer are saved in root files
# capacitances_ecalbarrel.root
# elecNoise_ecalbarrel.root
# in folder noise_capa_ecalbarrel
#
# Update December 2026 (G. Marchiori), with respect to create_noise_file_chargePreAmp_theta_update2025.py:
# - noise vs capacitance: ENC = sqrt(a * C^2 + b) fitted to the ENC vs capacitance of the GETROC (ex-CALOROC)
#   preamplifier for LAr from Aimie Laffitte (Omega), between 0 and 800 pF (the fit reproduces them within 1%);
#   before, points read from an earlier plot of Aimie Laffitte, giving a 16-42% higher ENC between 100 and 600 pF
# - reads the capacitances of create_capacitance_file_ecalbarrel.py (capacitances_perSource_ecalbarrel.root)
# - sampling fractions read from the reconstruction of the detector in FCC-config, or from a json file
#   (--sampling-fractions), instead of being written in the script
# - constants of the active material (W-value, recombination) for LAr or LKr, from the geometry (--geometry)
# - only one set of noise histograms, h_elecNoise_fcc_<layer> (read by the reconstruction): h_elecNoise_all_ and
#   h_elecNoise_withTraceCap_, identical to them since 2025, are no longer written
# - output files without "_theta" and "FCCee" in their names

from ROOT import TH1F, TCanvas, TLegend, TFile, gStyle, gPad
import ROOT
import argparse
import itertools
import json
import re
from datetime import date
import os, sys
import numpy as np
from scipy.optimize import curve_fit
from math import floor

## CLI arguments
parser = argparse.ArgumentParser(description="Calculate the electronics noise of the cells of the ECAL barrel vs theta")
parser.add_argument("--geometry", help="json file with the geometry numbers (from getECalBarrelNumbersForNoise.py): "
                    "active material and name of the detector (default: LAr, ALLEGRO_o1_v03)")
parser.add_argument("--sampling-fractions", help="json file with the sampling fractions of the layers (e.g. SF.json of "
                    "the sampling fraction calibration, with a list SF); default: those of the reconstruction of the "
                    "detector in FCC-config ($FCCCONFIG)")
parser.add_argument("--fccconfig-reco", help="reconstruction script of FCC-config from which to read the sampling "
                    "fractions (default: FullSim/ALLEGRO/<detector>/run_digi_reco.py in $FCCCONFIG, or the common "
                    "script ALLEGRO_common/run_digi_reco_common.py that it uses)")
args = parser.parse_args()

## ROOT style
ROOT.gROOT.SetBatch(ROOT.kTRUE)
ROOT.gStyle.SetPadTickY(1)
ROOT.gStyle.SetOptTitle(0)
ROOT.gStyle.SetOptStat(0)

## function to rescale the x-axis of a TGraph
def rescaleaxis(g, scale = 50e-12/1e-9):
    """This function rescales the x-axis on a TGraph."""
    N = g.GetN()
    x = g.GetX()
    for i in range(N):
        x[i] *= scale
    g.GetHistogram().Delete()
    g.SetHistogram(0)
    return

## find active material and detector geometry
active_material = "LAr"
detector = "ALLEGRO_o1_v03"
if args.geometry:
    with open(args.geometry) as f:
        geometry = json.load(f)
    active_material = geometry.get("active_material", active_material)
    detector = geometry.get("detector", detector)
print("Active material:", active_material, ", detector:", detector, "\n")

## capa -> noise conversion

# Retrieving a capa dependent function for the noise charge rms in terms of number of electrons
# - before 2025, from Martin: straight line through (100 pF, 4375 e) and (500 pF, 6750 e)
# - since December 2025, model of the Omega lab: ENC = sqrt(a * C^2 + b), fitted to the
# capacitance (pF) and ENC (electrons) points of the simulation of the GETROC (ex-CALOROC)
# preamplifier for LAr by Aimie Laffitte (December 2026), which the fit describes within
# 1% between 0 and 800 pF

# values by Aimie Laffitte (Dec. 2026)
points_capa = np.array([0., 10., 20., 30., 50., 70., 100., 220., 350., 500., 800.])
points_noise = np.array([614.58, 616.82, 620.94, 627.09, 645.33, 670.48, 720.02, 1010.47, 1405.62, 1896.34, 2912.09])
# before (points read from a plot of Aimie Laffitte, 16-42% higher ENC between 100 and 600 pF):
# points_capa = np.array([100.2, 199.8, 300, 400.2, 500.4, 600])
# points_noise = np.array([1020, 1254, 1546, 1878, 2239, 2610])

def noise_vs_capa(capacitance, a, b):
    return np.sqrt(a * capacitance**2 + b)
(a, b), _ = curve_fit(noise_vs_capa, points_capa, points_noise)

if active_material != "LAr":
    print("WARNING: the ENC vs capacitance points are those of the GETROC preamplifier for LAr: they are used also for "
          "%s, for which the shaping (drift time) may differ" % active_material)
print("Noise vs capacitance: ENC = sqrt(a * C^2 + b) with a = {a}, b = {b}".format(a=a, b=b))
print("  C [pF]   ENC [e-]   fit [e-]   fit/ENC - 1")
for capa, enc in zip(points_capa, points_noise):
    fit = noise_vs_capa(capa, a, b)
    print("  {:6.1f}   {:8.2f}   {:8.2f}   {:+6.2f}%".format(capa, enc, fit, 100. * (fit / enc - 1.)))
print()

def get_noise_charge_rms(capacitance):
    return noise_vs_capa(capacitance, a, b) # number of electrons

## Get the equivalent of 1 MeV energy deposit in a cell (absorber + active material + PCB)
## in terms of number of electrons in the charge pre-amplifier + shaper

# The cell merging strategy does not matter yet here to first approximation because the 1 MeV current
# equivalent will be the same in any merging scenarios (the current will be shared in more gaps
# when merging many cells, but all these current will then be 'summed' before reaching the readout).
# Merging many cells will pay back later, when more signal will be collected per read out channel
# compared to merging less cells, for the same noise values

# energy needed to create an electron-ion pair (W-value, eV):
# - LAr: 23.6 +- 0.3 eV (M. Miyajima et al., Phys. Rev. A 9 (1974) 1438)
# - LKr: 18.4 eV (E. Aprile, A. Bolotnikov, D. Chen and R. Mukherjee, Nucl. Instrum. Meth. A 327 (1993) 25)
w_medium = {"LAr": 23.6, "LKr": 18.4}

# fraction of the electron-ion pairs lost by recombination at the operating field:
# - LAr: 0.04, the value used so far (source not documented)
# - LKr: not known, the value of LAr is used
r_recomb_medium = {"LAr": 0.04, "LKr": 0.04}

# set w_active and r_recomb based on active medium, and print to screen
if active_material not in w_medium:
    sys.exit("ERROR: unknown active material %s (known: %s)" % (active_material, list(w_medium)))
w_active = w_medium[active_material]
r_recomb = r_recomb_medium[active_material]
if active_material != "LAr":
    print("WARNING: the recombination fraction of %s is not known: the value of LAr (%.2f) is used" % (active_material, r_recomb))
print("Active material %s: W = %.1f eV per electron-ion pair, recombination fraction = %.2f" % (active_material, w_active, r_recomb))

# calculate charge equivalent to 1 MeV for given value of the sampling fraction
def get_ref_charge(SF, E_dep = 1 * pow(10, 6)): #E_dep en eV, choose 1 MeV
    return E_dep * SF * (1 - r_recomb) / (2 * w_active) # nA, the factor 2 comes from: Q_tot = I_0 * t_drift * 1/2  (rectangle --> triangle), t_drift cancels out from the formula to get I_0 which has v_drift/d_gap (Ramo Shockley).
                                                     # Assumption: shaping time is similar or bigger to drift time

# print equivalent charge for typical SF of 0.16 and energy deposit of 1 MeV
print("Charge for an energy deposit of 1 MeV in a cell, for a sampling fraction of 0.16: %.0f e-\n" % get_ref_charge(0.16))

## Retrieve the sampling fractions in each layer

# either from a json file (--sampling-fractions), or from the reconstruction of the detector
# in FCC-config, so that the noise in MeV corresponds to the calibration of the cells in the reconstruction
def read_sampling_fractions_json(filename):
    with open(filename) as f:
        data = json.load(f)
    return [float(x) for x in (data["SF"] if isinstance(data, dict) else data)]

def read_sampling_fractions_fccconfig(filename):
    """Sampling fractions of the ECAL barrel set in a reconstruction script of FCC-config (the first line
    ecalBarrelSamplingFraction = ... that is not commented out), and the comment just before it (e.g. "# LAr+Pb")"""
    lines = open(filename).read().splitlines()
    for i, line in enumerate(lines):
        match = re.match(r'\s*ecalBarrelSamplingFraction\s*=\s*(\[.*)$', line)
        if match:
            comment = lines[i - 1].strip() if i > 0 and lines[i - 1].strip().startswith("#") else ""
            return [float(x) for x in eval(match.group(1), {"__builtins__": {}})], comment
    return None, ""

if args.sampling_fractions:
    SFfcc = read_sampling_fractions_json(args.sampling_fractions)
    print("Sampling fractions read from", args.sampling_fractions)
else:
    fccconfig = os.environ.get("FCCCONFIG", "")
    if args.fccconfig_reco:
        candidates = [args.fccconfig_reco]
    else:
        detector_reco = os.path.join(fccconfig, "FullSim", "ALLEGRO", detector, "run_digi_reco.py")
        if not os.path.isfile(detector_reco):
            sys.exit("ERROR: reconstruction of %s not found in FCC-config (%s): give the sampling fractions with "
                     "--sampling-fractions" % (detector, detector_reco))
        # the reconstruction of a detector uses the common script of ALLEGRO, where the sampling fractions are set
        candidates = [detector_reco, os.path.join(fccconfig, "FullSim", "ALLEGRO", "ALLEGRO_common", "run_digi_reco_common.py")]
    SFfcc = None
    for filename in candidates:
        if os.path.isfile(filename):
            SFfcc, comment = read_sampling_fractions_fccconfig(filename)
            if SFfcc:
                print("Sampling fractions read from", filename, ("(%s)" % comment if comment else ""))
                break
    if not SFfcc:
        sys.exit("ERROR: sampling fractions of the ECAL barrel not found in %s: give them with --sampling-fractions"
                 % candidates)
    # the sampling fractions in FCC-config are for one active material (e.g. "# LAr+Pb" or "# LKr+W" before them)
    other_materials = [m for m in w_medium if m != active_material and m in comment]
    if other_materials and active_material not in comment:
        sys.exit("ERROR: the sampling fractions in FCC-config are for %s (%s), not for %s: give them with "
                 "--sampling-fractions" % (other_materials[0], comment, active_material))

## print the sampling fractions
nLayers = len(SFfcc)
SF_rounded_forPrint = []
for SF in SFfcc:
    SF_rounded_forPrint.append(round(SF,3))
print('SF (rounded):', SF_rounded_forPrint, "\n")

## read the capacitance file
capa_filename = "capacitances_perSource_ecalbarrel.root"
if not os.path.exists(capa_filename):
    print("Error: capacitance file does not exist, please run first python create_capacitance_file_ecalbarrel.py")
    sys.exit(1)
print("Reading capacitance file", capa_filename)
fIn = TFile(capa_filename, "r")

## calculate the noise
print("Filling noise histograms and saving noise and capacitances to file")
output_folder = "noise_capa_ecalbarrel"
if not os.path.isdir(output_folder):
    os.makedirs(output_folder)
fSaveAll = TFile(os.path.join(output_folder, "capacitances_ecalbarrel.root"),"RECREATE")
fSave = TFile(os.path.join(output_folder, "elecNoise_ecalbarrel.root"),"RECREATE")

# histograms of capacitances (shield, trace, detector, total)
hCapShield = []
hCapTrace = []
hCapDetector = []
hCapTotal = []
# histograms of electronic noise (shield, trace, detector, total)
h_elecNoise_shield = []
h_elecNoise_trace = []
h_elecNoise_detector = []
h_elecNoise_total = []

# read capacitance graphs from files
for i in range (0, nLayers):
    nameShield = "hCapacitance_shields"+str(i)
    hCapShield.append(fIn.Get(nameShield))
    nameTrace = "hCapacitance_traces"+str(i)
    hCapTrace.append(fIn.Get(nameTrace))
    nameDetector = "hCapacitance_detector"+str(i)
    hCapDetector.append(fIn.Get(nameDetector))

# the sampling fractions must be those of the layers of the capacitance file
if not all(hCapShield) or fIn.Get("hCapacitance_shields"+str(nLayers)):
    sys.exit("ERROR: the number of sampling fractions (%d) differs from the number of layers in %s" % (nLayers, capa_filename))

# determine number of bins and theta range of capacitance histograms
index = 0
nbins = hCapShield[index].GetNbinsX()
thetaMin = hCapShield[index].GetXaxis().GetBinLowEdge(1)
thetaMax = hCapShield[index].GetXaxis().GetBinUpEdge(nbins)
print("number of bins ", nbins, ", thetaMin ", thetaMin, ", thetaMax ", thetaMax)

maximumCap = 0.
maximumNoise = 0.
summary90 = []
line_color_number = 1
line_style_number = 1

# fill the noise histograms, looping over the layers
for i in range (0, nLayers):
    if line_color_number == 10:
        line_color_number = 28
    if line_style_number > 10:
        line_style_number = 1

    # Prepare electronic noise histograms
    h_elecNoise_total.append( TH1F() )
    h_elecNoise_total[i].SetLineWidth(3)
    h_elecNoise_total[i].SetLineColor(line_color_number)
    h_elecNoise_total[i].SetLineStyle(line_style_number)
    h_elecNoise_total[i].SetBins(nbins, thetaMin, thetaMax)
    h_elecNoise_total[i].SetTitle("Default electronic noise: shield + detector + trace capacitance; #theta; Electronic noise [MeV]")
    h_elecNoise_total[i].SetName("h_elecNoise_fcc_"+str(i+1))

    h_elecNoise_shield.append( TH1F() )
    h_elecNoise_shield[i].SetLineWidth(3)
    h_elecNoise_shield[i].SetLineColor(line_color_number)
    h_elecNoise_shield[i].SetLineStyle(line_style_number)
    h_elecNoise_shield[i].SetBins(nbins, thetaMin, thetaMax)
    h_elecNoise_shield[i].SetTitle("Electronic noise - shields; #theta; Electronic noise [MeV]")
    h_elecNoise_shield[i].SetName("h_elecNoise_shield_"+str(i+1))

    h_elecNoise_trace.append( TH1F() )
    h_elecNoise_trace[i].SetLineWidth(3)
    h_elecNoise_trace[i].SetLineColor(line_color_number)
    h_elecNoise_trace[i].SetLineStyle(line_style_number)
    h_elecNoise_trace[i].SetBins(nbins, thetaMin, thetaMax)
    h_elecNoise_trace[i].SetTitle("Electronic noise -traces; #theta; Electronic noise [MeV]")
    h_elecNoise_trace[i].SetName("h_elecNoise_trace_"+str(i+1))

    h_elecNoise_detector.append( TH1F() )
    h_elecNoise_detector[i].SetLineWidth(3)
    h_elecNoise_detector[i].SetLineColor(line_color_number)
    h_elecNoise_detector[i].SetLineStyle(line_style_number)
    h_elecNoise_detector[i].SetBins(nbins, thetaMin, thetaMax)
    h_elecNoise_detector[i].SetTitle("Electronic noise - detector; #theta; Electronic noise [MeV]")
    h_elecNoise_detector[i].SetName("h_elecNoise_detector_"+str(i+1))

    #Total capacitance plot (shield + trace + detector)
    hCapTotal.append( TH1F() )
    hCapTotal[i].SetBins(nbins, thetaMin, thetaMax)
    hCapTotal[i].SetLineColor(line_color_number)
    hCapTotal[i].SetLineStyle(line_style_number)
    hCapTotal[i].SetLineWidth(3)
    hCapTotal[i].SetTitle("Total capacitance; #theta; Capacitance [pF]")
    hCapTotal[i].SetName("hCapacitance"+str(i))

    # noise calculation
    # find charge corresponding to 1 MeV and SF of this layer
    ref_charge_1mev = get_ref_charge(SFfcc[i])
    # for each bin, determine total capacitance, calculate the corresponding charge, and divide
    # by the charge corresponding to 1 MeV to get the noise in MeV instead of number of e-
    for ibin in range(0, nbins+1):
        capShield = hCapShield[i].GetBinContent(ibin)
        capTrace = hCapTrace[i].GetBinContent(ibin)
        capDetector = hCapDetector[i].GetBinContent(ibin)
        #total capacitance (since 2025 including the trace capacitance, as confirmed by C. de la Taille)
        capTotal = capShield + capTrace + capDetector
        hCapTotal[i].SetBinContent( ibin, capTotal )
        # Compute the noise
        noise_charge_rms = get_noise_charge_rms(capTotal)
        noise = noise_charge_rms / ref_charge_1mev
        noiseShield = get_noise_charge_rms(capShield) / ref_charge_1mev
        noiseTrace = get_noise_charge_rms(capTrace) / ref_charge_1mev
        noiseDetector = get_noise_charge_rms(capDetector) / ref_charge_1mev
        #find maximum for drawing of histograms
        if noise > maximumNoise:
            maximumNoise = noise
        if capTotal>maximumCap:
            maximumCap = capTotal

        #fill histogram
        #default: with traces
        h_elecNoise_total[i].SetBinContent(ibin, noise)
        h_elecNoise_shield[i].SetBinContent(ibin, noiseShield)
        h_elecNoise_trace[i].SetBinContent(ibin, noiseTrace)
        h_elecNoise_detector[i].SetBinContent(ibin, noiseDetector)
        if ibin==floor((nbins+1)/2):
            # values at theta = 90 degrees, printed below
            summary90.append((i, SFfcc[i], ref_charge_1mev, capShield, capTrace, capDetector, noise_charge_rms, noise,
                              noiseShield, noiseTrace, noiseDetector))
    line_color_number += 1
    line_style_number += 1

## print  noise at theta = 90 degrees in each layer (layers numbered from 0, as in the cell IDs
## the histograms are h_elecNoise_total_<layer + 1>)
print()
print("Noise at theta = 90 degrees:")
print("  layer    SF   Q(1 MeV)   C shield   C trace   C detector   C total     ENC     noise    noise    noise    noise")
print("                   [e-]       [pF]      [pF]       [pF]       [pF]      [e-]     total   shield    trace  detector")
print("                                                                                [MeV]    [MeV]    [MeV]    [MeV]")
for layer, sf, q, cs, ct, cd, enc, noise, noise_shield, noise_trace, noise_detector in summary90:
    print("  %5d  %5.3f  %8.0f   %8.1f  %8.1f   %8.1f   %8.1f  %7.0f   %6.4f   %6.4f   %6.4f   %6.4f"
          % (layer, sf, q, cs, ct, cd, cs + ct + cd, enc, noise, noise_shield, noise_trace, noise_detector))
print("  (noise of each source: noise of a cell with only its capacitance; they do not add up to the total, since the")
print("   ENC is not linear in the capacitance)")
print()

print("Maximum capacitance in detector [pF]:", maximumCap)
print("Maximum noise in detector [MeV]:", maximumNoise)
print()

## make plots
print("Plotting the results")
cCapacitance = TCanvas("cCapacitance","Capacitance per cell",800,600)
cCapacitance.cd()
#legend = TLegend(0.135,0.573,0.466,0.872)
legend = TLegend(0.135,0.693,0.8,0.892)
legend.SetBorderSize(0)
legend.SetLineColor(0)
legend.SetLineStyle(0)
legend.SetLineWidth(0)
legend.SetFillColor(0)
legend.SetFillStyle(0)
legend.SetHeader("Longitudinal layers")
legend.SetNColumns(4)
for i, h in enumerate(hCapTotal):
    h.SetMinimum(0)
    h.SetMaximum(maximumCap*1.5)
    h.GetYaxis().SetTitleOffset(1.4)
    if i == 0:
        h.Draw("")
    else:
        h.Draw("same")
    legend.AddEntry(h,"Layer " + str(i+1),"l")


# Prepare "nice" plots & save all capacitances + noise
fSaveAll.cd()

for h in hCapTotal:
    h.SetMinimum(0.)
    #h.SetMaximum(maximumCap*1.3)
    h.GetYaxis().SetTitleOffset(1.4)
    h.Write()

legend.Draw()
cCapacitance.Update()
cCapacitance.Write()
cCapacitance.Print(os.path.join(output_folder, "cCapacitance.png"))

for h in itertools.chain(h_elecNoise_total, h_elecNoise_shield, h_elecNoise_trace, h_elecNoise_detector):
    h.SetMinimum(0.)
    h.SetMaximum(maximumNoise*1.5)
    h.GetYaxis().SetTitleOffset(1.4)
    h.Write()

cNoise = TCanvas("cNoise","Electronic noise per cell",800,600)
cNoise.cd()
for i, h in enumerate(h_elecNoise_total):
    if i == 0:
        h.Draw("")
    else:
        h.Draw("same")

legend.Draw()
cNoise.Update()
cNoise.Write()
cNoise.Print(os.path.join(output_folder, "cNoise.png"))

legendP = TLegend(0.1,0.6,0.43,0.9)
legendP.SetHeader("Capacitance")

cCapParts = TCanvas("cCapParts","",1200,1000)
cCapParts.Divide(3,4)
for i in range (0, nLayers):
    cCapParts.cd(i+1)
    # since 2025 the total includes the traces, of up to a few hundred pF
    hCapTotal[i].SetMaximum(hCapTotal[i].GetBinContent(hCapTotal[i].GetMaximumBin()) * 1.2)

    hCapTotal[i].SetTitle("Layer "+str(i+1))
    hCapTotal[i].GetXaxis().SetTitleSize(0.045)
    hCapTotal[i].GetYaxis().SetTitleSize(0.045)
    hCapTotal[i].GetYaxis().SetTitleOffset(1.15)
    hCapTotal[i].SetLineColor(1)
    hCapTotal[i].SetLineStyle(1)
    hCapShield[i].SetLineColor(2)
    hCapShield[i].SetLineStyle(2)
    hCapTrace[i].SetLineColor(3)
    hCapTrace[i].SetLineStyle(3)
    hCapDetector[i].SetLineColor(4)
    hCapDetector[i].SetLineStyle(4)
    hCapTotal[i].Draw()
    hCapShield[i].Draw("same")
    hCapTrace[i].Draw("same")
    hCapDetector[i].Draw("same")
    gPad.Update()
    if i==0:
        legendP.AddEntry(hCapTotal[i],"total cap.","l")
        legendP.AddEntry(hCapShield[i],"shield cap.","l")
        legendP.AddEntry(hCapTrace[i],"trace cap.","l")
        legendP.AddEntry(hCapDetector[i],"detector cap.","l")
    legendP.Draw()

cCapParts.Write()
cCapParts.Print(os.path.join(output_folder, "cCapParts.png"))

#Save final noise plot (to be used in FCCSW)
fSave.cd()
for h in h_elecNoise_total:
    h.Write()

