# Material scan with the MaterialScan service of k4SimGeant4 (k4run material_scan.py, after replacing the placeholders
# #suffix, #etamax and #etabinning below).
# MaterialScan uses the navigation of TGeo, which cannot navigate through the layers of the drift chamber DCH_v2 (its
# twisted tubes, built as boolean combinations of hyperboloids and generic trapezoids): in the barrel, all the
# material behind it (ECAL, solenoid, HCAL) would be missing (https://github.com/key4hep/k4geo/issues/496).
# Workaround: the drift chamber is built without its layers (buildLayers="False"), i.e. with its vessel and its gas
# but without the cells and the wires: the material of the wires is missing (0.0014 X0 at 90 degrees, about 3% of the
# material of the tracker; the rest agrees with the scan of Geant4 within about 1%). This is done in copies of the
# compact files (of the drift chamber, and of the master file that includes it), written in a temporary directory.
# --dchBuildLayers keeps the original drift chamber. material_scan_g4.py does the scan with the navigation of Geant4
# (correct also with the layers, but slower), in the same output format.

from Configurables import MaterialScan
from Configurables import GeoSvc
import atexit
import os
import re
import shutil
import tempfile
from Gaudi.Configuration import INFO

from Configurables import ApplicationMgr
ApplicationMgr().EvtSel = 'None'
ApplicationMgr().EvtMax = 1
ApplicationMgr().OutputLevel = INFO

from k4FWCore.parseArgs import parser
defaultECalBarrelXML="ECalBarrel_thetamodulemerged.xml"
parser.add_argument("--trackeronly", action="store_true", help="Do material scan only for tracker", default=False)
parser.add_argument("--ecalonly", action="store_true", help="Do material scan only for ecal", default=False)
parser.add_argument("--ecalbarrelXML", default=defaultECalBarrelXML, type=str)
parser.add_argument("--dchBuildLayers", action="store_true", default=False,
                    help="build the layers of the drift chamber (the scan then misses the material behind it in the barrel)")

opts = parser.parse_known_args()[0]
trackeronly = opts.trackeronly
ecalonly = opts.ecalonly
if trackeronly and ecalonly:
    print("ERROR: trackeronly and ecalonly cannot be set simultaneously")
    exit
ecalbarrelXML = "FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/" + opts.ecalbarrelXML

# DD4hep geometry service
# parse the given xml file
path_to_detectors = os.environ.get("K4GEO", "")
geoservice = GeoSvc("GeoSvc")
if trackeronly:
    # the placeholder (a small vacuum box at the origin, see the xml file) allows to load the vertex detector and to
    # scan it correctly without the beam pipe
    detcards = [
        'FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/DectEmptyMaster.xml',
        os.path.join(os.environ.get("ALLEGRO") or os.path.abspath("../ALLEGRO"), "geometry", "IdPlaceholder.xml"),
        'FCCee/IDEA/compact/IDEA_o1_v04/VertexComplete_o1_v04.xml',
        'FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/DriftChamber_o1_v02.xml',
        'FCCee/IDEA/compact/IDEA_o1_v04/SiliconWrapper_o1_v02.xml',
    ]
elif ecalonly:
    detcards = [
        'FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/DectEmptyMaster.xml',
        ecalbarrelXML,
        'FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ECalEndcaps_Turbine_o1_v03.xml',
    ]
else:
    detcards = ['FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml']
detcards = [os.path.join(path_to_detectors, detcard) for detcard in detcards]  # absolute paths are kept as they are


def drift_chamber_without_layers(cards):
    """the compact files with the drift chamber built without its layers: copies of the compact file of the drift
    chamber with buildLayers="False", and of the master file of the whole detector that includes it, with absolute
    paths, in a temporary directory (removed at the end)"""
    dchName = "DriftChamber_o1_v02.xml"
    tmpdir = tempfile.mkdtemp(prefix="material_scan_geometry_", dir=os.getcwd())
    atexit.register(shutil.rmtree, tmpdir, ignore_errors=True)
    dchCopy = os.path.join(tmpdir, dchName)

    def copy_dch(path):
        text = open(path).read()
        if text.count('buildLayers="True"') != 1:
            raise RuntimeError(f'buildLayers="True" not found (once) in {path}')
        with open(dchCopy, "w") as f:
            f.write(text.replace('buildLayers="True"', 'buildLayers="False"'))

    newcards = []
    for card in cards:
        if os.path.basename(card) == dchName:
            copy_dch(card)
            newcards.append(dchCopy)
            continue
        text = open(card).read()
        if dchName not in text:
            newcards.append(card)
            continue
        # master file including the drift chamber: copy with absolute paths, including the copy of the drift chamber
        base = os.path.dirname(card)

        def absolute(match):
            ref = match.group(1)
            if os.path.basename(ref) == dchName:
                copy_dch(os.path.normpath(os.path.join(base, ref)))
                return f'ref="{dchCopy}"'
            if ref.startswith("/") or ref.startswith("$"):
                return match.group(0)
            return f'ref="{os.path.normpath(os.path.join(base, ref))}"'

        masterCopy = os.path.join(tmpdir, os.path.basename(card))
        with open(masterCopy, "w") as f:
            f.write(re.sub(r'ref="([^"]+)"', absolute, text))
        newcards.append(masterCopy)
    if not os.path.isfile(dchCopy):
        return cards
    print("Material scan with the drift chamber without its layers (buildLayers=False), compact files:",
          *newcards, sep="\n  ")
    return newcards


if not opts.dchBuildLayers:
    detcards = drift_chamber_without_layers(detcards)
geoservice.detectors = detcards
geoservice.OutputLevel = INFO
ApplicationMgr().ExtSvc += [geoservice]

# Material scan is done from the interaction point to the end of world volume.
# In order to use other end boundary, please provide the name of a thin, e.g. cylindrical volume.
# For instance adding envelopeName="BoundaryPostCalorimetry" will perform the scan only till the end of calorimetry.
# BoundaryPostCalorimetry is defined in Detector/DetFCChhECalInclined/compact/envelopePreCalo.xml
materialservice = MaterialScan("GeoDump")
materialservice.filename = "out_material_scan_#suffix.root"
# materialservice.etaBinning = 0.05
# materialservice.etaMax = 0.9
# full detector down to cos(theta)=0.9952 (theta = 7 degrees)
# materialservice.etaBinning = 0.1
# materialservice.etaMax = 2.8
# barrel down to cos(theta) = 0.766 (theta =  40 degrees)
# materialservice.etaBinning = 0.1
# materialservice.etaMax = 1.0
materialservice.etaBinning = float("#etabinning")
materialservice.etaMax = float("#etamax")
materialservice.nPhiTrials = 10
ApplicationMgr().ExtSvc += [materialservice]
