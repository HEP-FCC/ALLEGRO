from __future__ import print_function
import argparse

from plotstyle import FCCStyle

from math import tanh, acos, degrees
from array import array

import ROOT
ROOT.gROOT.SetBatch(ROOT.kTRUE)

import os
import colorsys

# fill colours of the materials, all different (a scan of the whole detector has about 30 materials, more than the 7
# colours of FCCStyle): the 10 colours of the matplotlib palette tab10 for the materials with the largest
# contributions, then their light variants (tab20) and the 20 colours of tab20b
PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5",
    "#393b79", "#5254a3", "#6b6ecf", "#9c9ede", "#637939", "#8ca252", "#b5cf6b", "#cedb9c", "#8c6d31", "#bd9e39",
    "#e7ba52", "#e7cb94", "#843c39", "#ad494a", "#d6616b", "#e7969c", "#7b4173", "#a55194", "#ce6dbd", "#de9ed6",
]


def distinct_colors(n):
    """n different ROOT colours: those of PALETTE, then hues spaced by the golden ratio if more are needed"""
    hexes = PALETTE[:n]
    for k in range(n - len(hexes)):
        r, g, b = colorsys.hsv_to_rgb((k * 0.618033988749895) % 1, 0.55, 0.85)
        hexes.append("#%02x%02x%02x" % (int(255 * r), int(255 * g), int(255 * b)))
    return [ROOT.TColor.GetColor(h) for h in hexes]


def main():
    parser = argparse.ArgumentParser(
        description='Material plotter vs theta or cos(theta)')
    parser.add_argument('--fname', "-f", dest='fname',
                        default="out_material_scan.root", type=str, help="name of file to read")
    # parser.add_argument('--cosThetaMax', "-c", dest='cosThetaMax', default=1.0, type=float, help="maximum cosine of polar angle")
    # parser.add_argument('--thetaMin', "-t", dest='thetaMin', default=0.0, type=float, help="minimum polar angle in degrees")
    parser.add_argument('--suffix', "-s", dest='suffix',
                        default="", type=str, help="suffix of output")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--cosThetaMax', "-c", dest='cosThetaMax',
                       default=argparse.SUPPRESS, type=float, help="maximum cosine of polar angle")
    group.add_argument('--thetaMin', "-t", dest='thetaMin', default=argparse.SUPPRESS,
                       type=float, help="minimum polar angle in degrees")

    args = parser.parse_args()
    suffix = args.suffix

    thetaMin = -1.
    cosThetaMax = -1.
    if 'cosThetaMax' in args or 'm' in args:
        cosThetaMax = float(args.cosThetaMax)
    else:
        thetaMin = float(args.thetaMin)

    f = ROOT.TFile.Open(args.fname, "read")
    tree = f.Get("materials")
    histDict = {}

    bins = []
    # retrieve the eta bins of the material scan
    # and convert to theta or cos(theta)
    for etaBin, entry in enumerate(tree):
        cosTheta = tanh(entry.eta)
        theta = degrees(acos(cosTheta))
        if abs(cosTheta) < 1e-9:
            if cosThetaMax > -1.:
                bins.append(0.0)
            else:
                bins.append(90.0)
        else:
            if cosThetaMax > -1.:
                bins.append(cosTheta)
            else:
                bins.append(theta)
    if thetaMin > -1.:
        bins.reverse()
    print(bins)

    # go through the eta bins and fill the histograms in the histDict, skipping air
    # keys in the histDict are the material names
    for etaBin, entry in enumerate(tree):
        nMat = entry.nMaterials
        for i in range(nMat):
            if entry.material.at(i) == "Air":
                continue
            if entry.material.at(i) not in histDict.keys():
                histDict[entry.material.at(i)] = {
                    "x0": ROOT.TH1F("", "", len(bins) - 1, array("f", bins)),
                    "lambda": ROOT.TH1F("", "", len(bins) - 1, array("f", bins)),
                    "depth": ROOT.TH1F("", "", len(bins) - 1, array("f", bins)),
                }
            hs = histDict[entry.material.at(i)]
            if cosThetaMax > -1:
                hs["x0"].SetBinContent(
                    etaBin + 1, hs["x0"].GetBinContent(etaBin + 1) + entry.nX0.at(i))
                hs["lambda"].SetBinContent(
                    etaBin + 1, hs["lambda"].GetBinContent(etaBin + 1) + entry.nLambda.at(i))
                hs["depth"].SetBinContent(
                    etaBin + 1, hs["depth"].GetBinContent(etaBin + 1) + entry.matDepth.at(i))
            else:
                binToFill = len(bins) - etaBin - 1
                hs["x0"].SetBinContent(
                    binToFill, hs["x0"].GetBinContent(binToFill) + entry.nX0.at(i))
                hs["lambda"].SetBinContent(
                    binToFill, hs["lambda"].GetBinContent(binToFill) + entry.nLambda.at(i))
                hs["depth"].SetBinContent(binToFill, hs["depth"].GetBinContent(
                    binToFill) + entry.matDepth.at(i))

    axis_titles = ["Number of X_{0}",
                   "Number of #lambda", "Material depth [cm]"]

    # This loop does the drawing, sets the style and saves the pdf files
    os.makedirs("plots/material/", exist_ok=True)
    #if not os.path.isdir("plots"):
    #    os.mkdir("plots")

    # fixed order of the materials, by decreasing total number of X0 over the scan (the largest at the bottom of the
    # stacks), and the same colours in all the plots: the order in which the materials are stored in the file depends
    # on the scan (e.g. TGeo or Geant4), and would give different colours to the same material
    materials = sorted(histDict.keys(), key=lambda m: (-histDict[m]["x0"].Integral(), str(m)))
    fillcolors = distinct_colors(len(materials))

    for plot, title in zip(["x0", "lambda", "depth"], axis_titles):
        legend = ROOT.TLegend(.25, .65, .44, .94)
        if len(materials) > 12:
            # many materials: two columns
            legend = ROOT.TLegend(.20, .65, .62, .94)
            legend.SetNColumns(2)
        legend.SetLineColor(0)
        ths = ROOT.THStack()
        entries = []
        for i, material in enumerate(materials):
            linecolor = 1
            fillcolor = fillcolors[i]
            histDict[material][plot].SetLineColor(linecolor)
            histDict[material][plot].SetFillColor(fillcolor)
            histDict[material][plot].SetLineWidth(1)
            histDict[material][plot].SetFillStyle(1001)

            ths.Add(histDict[material][plot])
            entries.append((histDict[material][plot], material))
        # legend from the top to the bottom of the stacks
        for hist, material in reversed(entries):
            legend.AddEntry(hist, material, "f")

        # debug
        # hcont = ROOT.TH1F(ths.GetStack().Last())
        # for j in range(hcont.GetNbinsX()):
        #    print(hcont.GetBinLowEdge(j + 1),
        #          hcont.GetBinLowEdge(j + 1) + hcont.GetBinWidth(j + 1),
        #          hcont.GetBinContent(j + 1))
        cv = ROOT.TCanvas()
        if cosThetaMax > -1:
            haxis = ROOT.TH2F("haxis", "haxis", 1, -args.cosThetaMax,
                              args.cosThetaMax, 1, 0.0, 1.5 * ths.GetMaximum())
            haxis.GetXaxis().SetTitle("cos(#theta)")
        else:
            haxis = ROOT.TH2F("haxis", "haxis", 1, args.thetaMin,
                              180. - args.thetaMin, 1, 0.0, 1.5 * ths.GetMaximum())
            haxis.GetXaxis().SetTitle("#theta [#circ]")
        haxis.Draw("AXIS")
        haxis.GetYaxis().SetTitle(title)
        ths.Draw("SAME")
        haxis.Draw("AXISSAME")
        legend.Draw()
        if cosThetaMax > -1:
            cv.Print("plots/material/" + plot + "_vs_costheta" + suffix + ".pdf")
            cv.Print("plots/material/" + plot + "_vs_costheta" + suffix + ".png")
        else:
            cv.Print("plots/material/" + plot + "_vs_theta" + suffix + ".pdf")
            cv.Print("plots/material/" + plot + "_vs_theta" + suffix + ".png")

        if cosThetaMax > -1:
            haxis2 = ROOT.TH2F("haxis2", "haxis2", 1, 0,
                               args.cosThetaMax, 1, 0.0, 1.5 * ths.GetMaximum())
            haxis2.GetXaxis().SetTitle("cos(#theta)")
        else:
            haxis2 = ROOT.TH2F("haxis2", "haxis2", 1, args.thetaMin,
                               90.0, 1, 0.0, 1.5 * ths.GetMaximum())
            haxis2.GetXaxis().SetTitle("#theta [#circ]")
        haxis2.Draw("AXIS")
        haxis2.GetYaxis().SetTitle(title)
        ths.Draw("SAME")
        haxis2.Draw("AXISSAME")
        legend.Draw()
        if cosThetaMax > -1:
            cv.Print("plots/material/" + plot + "_vs_costheta_pos" + suffix + ".pdf")
            cv.Print("plots/material/" + plot + "_vs_costheta_pos" + suffix + ".png")
        else:
            cv.Print("plots/material/" + plot + "_vs_theta_pos" + suffix + ".pdf")
            cv.Print("plots/material/" + plot + "_vs_theta_pos" + suffix + ".png")


if __name__ == "__main__":
    FCCStyle.initialize()
    # PNG files with 3 times more pixels than the canvas (sharper text, same layout as the PDF files)
    ROOT.gStyle.SetImageScaling(3.)
    main()
