#!/usr/bin/env python
# material_scan_g4.py
#
# Material scan of ALLEGRO (whole detector, tracker only or ECAL only) with the Geant4 navigation, written in the
# format of the material scan of k4SimGeant4 (MaterialScan, see material_scan.py), so that the plots can be made with
# material_plot_vs_theta.py.
#
# Why: MaterialScan uses the navigation of TGeo (DD4hep MaterialManager), which before DD4hep v01-40
# (https://github.com/AIDASoft/DD4hep/pull/1753) gets stuck in the gas of the drift chamber DCH_v2: in the barrel all
# the material behind it (ECAL, solenoid, HCAL) is then missing (https://github.com/key4hep/k4geo/issues/496). The
# simulation is not affected, since Geant4 navigates the drift chamber correctly. This script is an independent
# cross-check of material_scan.py (with the fix, they agree within about 1% for the whole detector), and works also
# with older versions of DD4hep, but it is slower (minutes instead of seconds).
#
# How: g4PolarAngleScan (DD4hep) shoots geantinos from the origin with ddsim, in random directions uniform in eta, and
# records the material they cross (Geant4MaterialScanner), averaged over the geantinos of each eta interval. Its
# per-material histograms are converted here into the tree "materials" of MaterialScan: one entry per eta interval
# (eta = lower edge of the interval, as in MaterialScan), with the materials crossed and, for each of them, the
# number of radiation lengths, of interaction lengths and the depth (cm).
#
# usage (Key4hep environment set up):
#   python material_scan_g4.py [--trackeronly | --ecalonly [--ecalbarrelXML <file>]] [--etaMax 2.7] \
#       [--etaBinning 0.1] [--eventsPerBin 200] [--output out_material_scan.root]
# The geometry is that of $K4GEO; --trackeronly and --ecalonly load the same parts of the detector as material_scan.py.

import argparse
from array import array
import os
import re
import shutil
import subprocess
import sys
import tempfile

parser = argparse.ArgumentParser(description="Material scan of ALLEGRO with the Geant4 navigation (g4PolarAngleScan), "
                                 "in the format of the material scan of k4SimGeant4")
group = parser.add_mutually_exclusive_group()
group.add_argument("--trackeronly", action="store_true", help="scan only the tracker")
group.add_argument("--ecalonly", action="store_true", help="scan only the ECAL (barrel and endcaps)")
parser.add_argument("--ecalbarrelXML", default="ECalBarrel_thetamodulemerged.xml",
                    help="compact file of the ECAL barrel, in the directory of ALLEGRO_o1_v03 or absolute (with --ecalonly)")
parser.add_argument("--detector", default="FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml",
                    help="compact file of the full detector (without --trackeronly and --ecalonly), relative to $K4GEO "
                    "or absolute")
parser.add_argument("--detectorDir", default="FCCee/ALLEGRO/compact/ALLEGRO_o1_v03",
                    help="directory of the compact files, relative to $K4GEO")
parser.add_argument("--etaMax", type=float, default=2.7, help="scan from -etaMax to etaMax")
parser.add_argument("--etaBinning", type=float, default=0.1, help="width of the eta intervals")
parser.add_argument("--eventsPerBin", type=int, default=200,
                    help="geantinos per eta interval (on average: their directions are random)")
parser.add_argument("--seed", type=int, default=None, help="seed of the random numbers of the gun")
parser.add_argument("--timeout", type=int, default=36000, help="timeout of ddsim (s)")
parser.add_argument("--output", default="out_material_scan.root", help="output file")
parser.add_argument("--keep", action="store_true", help="keep the temporary directory (wrapper compact file, logs)")
args = parser.parse_args()

k4geo = os.environ.get("K4GEO")
if not k4geo:
    sys.exit("ERROR: K4GEO is not set: set up the Key4hep environment first")
detdir = os.path.join(k4geo, args.detectorDir)
allegro = os.environ.get("ALLEGRO") or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# the parts of the detector, as in material_scan.py: the first file is the master file (world, materials, dimensions)
if args.trackeronly:
    # the placeholder (a small box with id -1 and no readout) is needed to load the passive elements of the vertex
    # detector with a dummy readout (see IdPlaceholder.xml)
    detcards = [
        os.path.join(detdir, "DectEmptyMaster.xml"),
        os.path.join(allegro, "geometry", "IdPlaceholder.xml"),
        os.path.join(k4geo, "FCCee/IDEA/compact/IDEA_o1_v04/VertexComplete_o1_v04.xml"),
        os.path.join(detdir, "DriftChamber_o1_v02.xml"),
        os.path.join(k4geo, "FCCee/IDEA/compact/IDEA_o1_v04/SiliconWrapper_o1_v02.xml"),
    ]
elif args.ecalonly:
    detcards = [
        os.path.join(detdir, "DectEmptyMaster.xml"),
        os.path.join(detdir, args.ecalbarrelXML),
        os.path.join(detdir, "ECalEndcaps_Turbine_o1_v03.xml"),
    ]
else:
    detcards = [os.path.join(k4geo, args.detector)]  # absolute paths are kept
for card in detcards:
    if not os.path.isfile(card):
        sys.exit(f"ERROR: compact file {card} not found")

output = os.path.abspath(args.output)
tmpdir = tempfile.mkdtemp(prefix="material_scan_g4_", dir=os.path.dirname(output))


def wrapper_compact(cards, path):
    """g4PolarAngleScan takes one compact file: write a copy of the master file (cards[0]) with absolute paths, which
    also includes the other files"""
    base = os.path.dirname(cards[0])

    def absolute(match):
        ref = match.group(1)
        if ref.startswith("/") or ref.startswith("$"):
            return match.group(0)
        return f'ref="{os.path.normpath(os.path.join(base, ref))}"'

    text = re.sub(r'ref="([^"]+)"', absolute, open(cards[0]).read())
    includes = "".join(f'  <include ref="{os.path.abspath(card)}"/>\n' for card in cards[1:])
    text = text.replace("</lccdd>", includes + "</lccdd>")
    with open(path, "w") as f:
        f.write(text)


if len(detcards) > 1:
    compact = os.path.join(tmpdir, "compact.xml")
    wrapper_compact(detcards, compact)
else:
    compact = detcards[0]
print("Compact files:", *detcards, sep="\n  ")

# scan with g4PolarAngleScan, in eta, run in the temporary directory (where ddsim writes its output)
scan = os.path.join(tmpdir, "g4scan.root")
cmd = ["g4PolarAngleScan", "--compactFile", compact, "--outputFile", scan, "--angleDef", "eta",
       "--minValue", str(-args.etaMax), "--maxValue", str(args.etaMax), "--angleBinning", str(args.etaBinning),
       "--eventsPerBin", str(args.eventsPerBin), "--timeOut", str(args.timeout), "--suppressPlotExport", "--noPilot"]
if args.seed is not None:
    cmd += ["--seed", str(args.seed)]
print("Running:", " ".join(cmd), flush=True)
ret = subprocess.run(cmd, cwd=tmpdir)
if ret.returncode != 0 or not os.path.isfile(scan):
    sys.exit(f"ERROR: g4PolarAngleScan failed (exit code {ret.returncode}), see its output above and {tmpdir}")

# conversion to the tree of MaterialScan
import ROOT  # noqa: E402 (after the scan, so that a missing environment is reported first)

fin = ROOT.TFile.Open(scan)
hists = {}
for quantity in ["x0", "lambda", "depth"]:
    stack = fin.Get(f"hs_{quantity}")
    if not stack:
        sys.exit(f"ERROR: no THStack hs_{quantity} in {scan}")
    hists[quantity] = {h.GetTitle(): h for h in stack.GetHists()}
materials = list(hists["depth"])
axis = hists["depth"][materials[0]].GetXaxis()

fout = ROOT.TFile(output, "RECREATE")
tree = ROOT.TTree("materials", "material scan (g4PolarAngleScan)")
etaValue = array("d", [0.])
nMat = array("I", [0])
nX0 = ROOT.std.vector("double")()
nLambda = ROOT.std.vector("double")()
matDepth = ROOT.std.vector("double")()
material = ROOT.std.vector("string")()
tree.Branch("eta", etaValue, "eta/D")
tree.Branch("nMaterials", nMat, "nMaterials/i")
tree.Branch("nX0", nX0)
tree.Branch("nLambda", nLambda)
tree.Branch("matDepth", matDepth)
tree.Branch("material", material)
for b in range(1, axis.GetNbins() + 1):
    nX0.clear()
    nLambda.clear()
    matDepth.clear()
    material.clear()
    for name in materials:
        depth = hists["depth"][name].GetBinContent(b)
        if depth <= 0:
            continue
        material.push_back(name)
        matDepth.push_back(depth / 10.)  # mm -> cm, as in MaterialScan
        nX0.push_back(hists["x0"][name].GetBinContent(b))
        nLambda.push_back(hists["lambda"][name].GetBinContent(b))
    etaValue[0] = axis.GetBinLowEdge(b)
    nMat[0] = material.size()
    tree.Fill()
tree.Write()
# the histograms of g4PolarAngleScan, for reference
fout.mkdir("g4PolarAngleScan").cd()
for quantity in ["x0", "lambda", "depth"]:
    fin.Get(f"hs_{quantity}").Write()
fout.Close()
fin.Close()
print(f"Material scan written to {output} ({axis.GetNbins()} eta intervals, {len(materials)} materials)")

if args.keep:
    print("Temporary files in", tmpdir)
else:
    shutil.rmtree(tmpdir)
