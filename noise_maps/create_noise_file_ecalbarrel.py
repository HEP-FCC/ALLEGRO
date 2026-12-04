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
# - only one set of noise histograms, h_elecNoise_fcc_<layer> (read by the reconstruction): h_elecNoise_all_ and
#   h_elecNoise_withTraceCap_, identical to them since 2025, are no longer written
# - output files without "_theta" and "FCCee" in their names

from ROOT import TH1F, TCanvas, TLegend, TFile, gStyle, gPad
import ROOT
import itertools
from datetime import date
import os, sys
import numpy as np
from scipy.optimize import curve_fit
from math import floor

ROOT.gROOT.SetBatch(ROOT.kTRUE)
ROOT.gStyle.SetPadTickY(1)
ROOT.gStyle.SetOptTitle(0)

def rescaleaxis(g, scale = 50e-12/1e-9):
    """This function rescales the x-axis on a TGraph."""
    N = g.GetN()
    x = g.GetX()
    for i in range(N):
        x[i] *= scale
    g.GetHistogram().Delete()
    g.SetHistogram(0)
    return

# you need the noise charge rms as a function of capacitance
# you need to further get, for each layer, the collected charge corresponding to an energy deposit of 1 MeV in the cell (cell considered including the energy in absorber and PCB), the cell merging strategy does not matter yet here to first approximation because the 1 MeV current equivalent will be the same in any merging scenarios (the current will be shared in more gaps when merging many cells, but all these current will then be 'summed' before to reach the readout). Merging many cells will pay back later, when more signal will be collected per read out channel compared to merging less cells, for the same noise values

# Retrieving a capa dependent function for the noise charge rms in terms of number of electrons
# before 2025, from Martin: straight line through (100 pF, 4375 e) and (500 pF, 6750 e)
# since December 2025, model of the Omega lab: ENC = sqrt(a * C^2 + b), fitted to the capacitance (pF) and ENC
# (electrons) points of the simulation of the GETROC (ex-CALOROC) preamplifier for LAr by Aimie Laffitte (December
# 2026), which the fit describes within 1% between 0 and 800 pF
points_capa = np.array([0., 10., 20., 30., 50., 70., 100., 220., 350., 500., 800.])
points_noise = np.array([614.58, 616.82, 620.94, 627.09, 645.33, 670.48, 720.02, 1010.47, 1405.62, 1896.34, 2912.09])
# before (points read from a plot of Aimie Laffitte, 16-42% higher ENC between 100 and 600 pF):
# points_capa = np.array([100.2, 199.8, 300, 400.2, 500.4, 600])
# points_noise = np.array([1020, 1254, 1546, 1878, 2239, 2610])
def noise_vs_capa(capacitance, a, b):
    return np.sqrt(a * capacitance**2 + b)
(a, b), _ = curve_fit(noise_vs_capa, points_capa, points_noise)
print("Noise vs capacitance: ENC = sqrt(a * C^2 + b) with a = {a}, b = {b}".format(a=a, b=b))
print("  C [pF]   ENC [e-]   fit [e-]   fit/ENC - 1")
for capa, enc in zip(points_capa, points_noise):
    fit = noise_vs_capa(capa, a, b)
    print("  {:6.1f}   {:8.2f}   {:8.2f}   {:+6.2f}%".format(capa, enc, fit, 100. * (fit / enc - 1.)))
print()
def get_noise_charge_rms(capacitance):
    return noise_vs_capa(capacitance, a, b) # number of electrons

# Get the equivalent of 1 MeV energy deposit in a cell (absorber + Lar) in terms of number of electrons in the charge pre-amplifier + shaper
r_recomb = 0.04
w_lar = 23.6 # eV needed to create a ion/electron pair
def get_ref_charge(SF, E_dep = 1 * pow(10, 6)): #E_dep en eV, choose 1 MeV
    return E_dep * SF * (1 - r_recomb) / (2 * w_lar) # nA, the factor 2 comes from: Q_tot = I_0 * t_drift * 1/2  (rectangle --> triangle), t_drift cancels out from the formula to get I_0 which has v_drift/d_gap (Ramo Shockley).
                                                     # Assumption: shaping time is similar or bigger to drift time

# Sampling fraction in each layer
# numbers updated for v03 model with 1536 modules and 11 layers, calculated with ddsim
SFfcc = [0.3800493723322256] * 1 + [0.13494147915064658] * 1 + [0.142866851721152] * 1 + [0.14839315921940666] * 1 + [0.15298362570665006] * 1 + [0.15709704561942747] * 1 + [0.16063717490147533] * 1 + [0.1641723795419055] * 1 + [0.16845490287689746] * 1 + [0.17111520115997653] * 1 + [0.1730605163148862] * 1
nLayers = len(SFfcc)

print("##########: ", get_ref_charge(0.16))

SF_rounded_forPrint = []
for SF in SFfcc:
    SF_rounded_forPrint.append(round(SF,2))
print('SF:', SF_rounded_forPrint)

#filename = "ecalBarrelFCCee_"+flagImpedance+"Ohm_"+flagTraces+"_"+str(flagsShieldsWidth)+"shieldWidth"
capa_filename = "capacitances_perSource_ecalbarrel.root"
if not os.path.exists(capa_filename):
    print("Error: capacitance file does not exist, please run first python create_capacitance_file_ecalbarrel.py")
    sys.exit(1)
print("Reading capacitance file", capa_filename)
fIn = TFile(capa_filename, "r")

#output_folder = "noise_capa_" + date.today().strftime("%y%m%d")
output_folder = "noise_capa_ecalbarrel"
if not os.path.isdir(output_folder):
    os.makedirs(output_folder)
fSaveAll = TFile(os.path.join(output_folder, "capacitances_ecalbarrel.root"),"RECREATE")
fSave = TFile(os.path.join(output_folder, "elecNoise_ecalbarrel.root"),"RECREATE")

gStyle.SetOptStat(0)

#TH1 with capacitances
hCapShield = []
hCapTrace = []
hCapDetector = []
hCapTotal = []
# electronic noise histograms
# total noise (shield + trace + detector capacitance, before 2025 without trace capacitance), read by the noise tools
# of the reconstruction (the histograms h_elecNoise_all and h_elecNoise_withTraceCap, identical to these since 2025,
# are no longer written)
h_elecNoise_fcc = []
h_elecNoise_shield = []
h_elecNoise_trace = []
h_elecNoise_detector = []

#Read graphs from files
for i in range (0, nLayers):
    nameShield = "hCapacitance_shields"+str(i)
    hCapShield.append(fIn.Get(nameShield))
    nameTrace = "hCapacitance_traces"+str(i)
    hCapTrace.append(fIn.Get(nameTrace))
    nameDetector = "hCapacitance_detector"+str(i)
    hCapDetector.append(fIn.Get(nameDetector))

index = 0
nbins = hCapShield[index].GetNbinsX()
thetaMin = hCapShield[index].GetXaxis().GetBinLowEdge(1)
thetaMax = hCapShield[index].GetXaxis().GetBinUpEdge(nbins)
print("number of bins ", nbins, ", thetaMin ", thetaMin, ", thetaMax ", thetaMax)

maximumCap = 0.
maximumNoise = 0.

line_color_number = 1
line_style_number = 1
for i in range (0, nLayers):
    if line_color_number == 10:
        line_color_number = 28
    if line_style_number > 10:
        line_style_number = 1
    #Prepare electronic noise histograms
    h_elecNoise_fcc.append( TH1F() )
    h_elecNoise_fcc[i].SetLineWidth(3)
    h_elecNoise_fcc[i].SetLineColor(line_color_number)
    h_elecNoise_fcc[i].SetLineStyle(line_style_number)
    h_elecNoise_fcc[i].SetBins(nbins, thetaMin, thetaMax)
    h_elecNoise_fcc[i].SetTitle("Default electronic noise: shield + detector + trace capacitance; #theta; Electronic noise [MeV]")
    h_elecNoise_fcc[i].SetName("h_elecNoise_fcc_"+str(i+1))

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

    ref_charge_1mev = get_ref_charge(SFfcc[i])
    if i != 0:
        print(noise_charge_rms)
    print(i, " ", ref_charge_1mev)
    for ibin in range(0, nbins+1):
        capShield = hCapShield[i].GetBinContent(ibin)
        capTrace = hCapTrace[i].GetBinContent(ibin)
        capDetector = hCapDetector[i].GetBinContent(ibin)
        #total capacitance (since 2025 including the trace capacitance, as confirmed by C. de la Taille)
        hCapTotal[i].SetBinContent( ibin, capShield + capTrace + capDetector )
        # Compute the NOISE
        noise_charge_rms = get_noise_charge_rms(capShield + capTrace + capDetector)
        noise = noise_charge_rms / (ref_charge_1mev)
        noiseShield = get_noise_charge_rms(capShield) / ref_charge_1mev
        noiseTrace = get_noise_charge_rms(capTrace) / ref_charge_1mev
        noiseDetector = get_noise_charge_rms(capDetector) / ref_charge_1mev
        #find maximum for drawing of histograms
        if noise > maximumNoise:
            maximumNoise = noise
        if (capShield + capTrace + capDetector)>maximumCap:
            maximumCap = (capShield + capTrace + capDetector)

        #fill histogram
        #default: with traces
        h_elecNoise_fcc[i].SetBinContent(ibin, noise)
        h_elecNoise_shield[i].SetBinContent(ibin, noiseShield)
        h_elecNoise_trace[i].SetBinContent(ibin, noiseTrace)
        h_elecNoise_detector[i].SetBinContent(ibin, noiseDetector)
        if ibin==floor((nbins+1)/2):
            print("layer %d" %(i+1), "eta==0: capacitance %.0f pF," %( capShield + capTrace + capDetector ), "total elec. noise %.4f MeV" %noise, "elec. noise without trace cap. %.4f MeV" %(get_noise_charge_rms(capShield + capDetector) / ref_charge_1mev))
    line_color_number += 1
    line_style_number += 1

#print maximumCap, maximumNoise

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

#maximumCap = 1200.
#maximumNoise = 0.04

for h in itertools.chain(h_elecNoise_fcc, h_elecNoise_shield, h_elecNoise_trace, h_elecNoise_detector):
    h.SetMinimum(0.)
    h.SetMaximum(maximumNoise*1.5)
    h.GetYaxis().SetTitleOffset(1.4)
    h.Write()

cNoise = TCanvas("cNoise","Electronic noise per cell",800,600)
cNoise.cd()
for i, h in enumerate(h_elecNoise_fcc):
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
for h in h_elecNoise_fcc:
    h.Write()

#closeInput = raw_input("Press ENTER to exit")
