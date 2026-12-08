# Recipes to update the noise maps

## Barrel

### Step 1

initialize FCCSW environment

```source /cvmfs/sw-nightlies.hsf.org/key4hep/setup.sh```

### Step 2 (optional)

extract the numbers of the geometry used in the calculation (dimensions, segmentation, length of the layers along the
electrode) from a dry run of the simulation and from the compact file of the ECAL barrel

```
mkdir -p log
ddsim --numberOfEvents 0 --enableGun --compactFile $K4GEO/FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml --runType run > log/dryRunForNoise.log 2>&1
python getECalBarrelNumbersForNoise.py --log log/dryRunForNoise.log --output ecalBarrelNumbersForNoise.json
```

Without this step, the capacitance script uses the numbers of ALLEGRO_o1_v03 written in it.

### Step 3

run capacitance script for calculating capacitance maps

```python create_capacitance_file_ecalbarrel.py --geometry ecalBarrelNumbersForNoise.json```

(or without `--geometry` to use the numbers written in the script)

The output is `capacitances_perSource_ecalbarrel.root`, with the capacitances between the signal
pads and the shields, between the signal pads and the absorbers (detector), and of the signal traces, for each layer
as a function of theta. The noise corresponds to the simulated detector: the lengths of the layers and the thickness of
the PCB are those of the geometry (if the thicknesses of the layers of the PCB in the script give a different total,
they are scaled to it, with a warning). The capacitances per length of the shields and of the signal traces are
measured values (see the comments in the script).

### Step 4

run capacitance-to-noise conversion script for getting noise maps

```python create_noise_file_ecalbarrel.py --geometry ecalBarrelNumbersForNoise.json [--sampling-fractions SF.json]```

The noise in electrons is obtained from the total capacitance (shields + detector + traces) with a fit of the
ENC vs capacitance of the GETROC (ex-CALOROC) preamplifier of the Omega lab, and converted to MeV with the constants of
the active material (energy per electron-ion pair and recombination, for LAr or LKr, from `--geometry`; default LAr)
and with the sampling fractions of the layers. These are by default those of the reconstruction of the detector in
FCC-config (`$FCCCONFIG/FullSim/ALLEGRO/<detector>/run_digi_reco.py`, or the common script that it uses), so that the
noise corresponds to the calibration of the cells in the reconstruction; other ones (e.g. for LKr/W, for which
FCC-config has only commented-out values) can be given with `--sampling-fractions` (json file with a list `SF`, as the
`SF.json` of the sampling fraction calibration). For LKr, the ENC of the preamplifier for LAr is used, with a warning.
The output is `noise_capa_ecalbarrel/elecNoise_ecalbarrel.root`, with the noise of each layer vs theta in the
histograms `h_elecNoise_fcc_<layer>` read by the reconstruction (and the contributions of each capacitance), and
supporting plots in the same directory.

### Step 5

create the noise map

```k4run noise_map.py --detector FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml --subdetectors ecalb```

The output is `cellNoise_map_electronicsNoiseLevel_ecalB_ECalBarrelModuleThetaMerged.root`.

The script `createNoiseMaps.sh` runs all the steps of the barrel and of the endcap, and creates the noise maps of the
ECAL barrel, of the ECAL endcap, of the ECAL and of ECAL+HCAL. It ends with the list of the files read by the
reconstruction (FCC-config) and of their names on the FCCSW web site
(https://fccsw.web.cern.ch/fccsw/filesForSimDigiReco/ALLEGRO/ALLEGRO_o1_v03), which are also the references of the
tests in `test/` (`ctest_ECalBarrel_noise.sh`, `ctest_turbineECalEndcap_noise.sh`, `ctest_fulldet_noise.sh`):

| file made here | name on the FCCSW web site |
|---|---|
| `noise_capa_ecalbarrel/elecNoise_ecalbarrel.root` | `elecNoise_ecalbarrel.root` |
| `noise_capa_ecalendcap/elecNoise_ecalendcap.root` | `elecNoise_ecalendcap.root` |
| `cellNoise_map_electronicsNoiseLevel_ecalB_ECalBarrelModuleThetaMerged.root` | (same name) |
| `cellNoise_map_electronicsNoiseLevel_ecalE_ECalEndcapTurbine.root` | `cellNoise_map_endcapTurbine_electronicsNoiseLevel.root` |
| `cellNoise_map_electronicsNoiseLevel_ecalB_ECalBarrelModuleThetaMerged_ecalE_ECalEndcapTurbine_hcalB_HCalBarrelReadout_hcalE_HCalEndcapReadout.root` | (same name) |

The files of the ECAL barrel of December 2026 (new noise model) have new names (`elecNoise_ecalbarrel.root` and the
map of the ECAL barrel), so that the previous files (`elecNoise_ecalBarrelFCCee_theta.root` and
`cellNoise_map_electronicsNoiseLevel_ecalB_thetamodulemerged.root`) stay available for the previous versions of
FCC-config; the ECAL+HCAL map has been replaced (the previous one had no noise in the ECAL endcap). When the reference
files change (e.g. a new geometry or new noise parameters), the tests fail: make the files with `createNoiseMaps.sh`,
check them, and upload them to the FCCSW web site (with new names if the previous ones are used by released versions
of FCC-config).


## Endcap

### Step 1

initialize FCCSW environment

```source /cvmfs/sw-nightlies.hsf.org/key4hep/setup.sh```

### Step 2

Prepare a root file with the capacitances of all the cells.  The current implementation only considers the transmission line capacitances (the absorber/pad capacitance in small by comparison).
Currently this is done by executing

```python create_capacitance_file_ecalendcap_simple.py FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml```

The "simple" in the filename reflects the fact that this is a very basic implementation and considers only the distance from the readout cell to the back of the detector, not the distance of the actual path a trace might take when the readout board lyout is done.

The output is `capacitances_ecalendcap.root`.

### Step 3

Convert the capacitances to noise histograms.

```python create_noise_file_ecalendcap.py FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml```

This first converts from capacitance to noise in electrons, assuming cold
electronics, with that conversion taken from Omega lab measurements as reported in https://indico.cern.ch/event/1545838/contributions/6831866/attachments/3194785/5686292/capa_and_noise_juska_v0.pdf.

Next the number of electrons is converted to MeV, based on the assumption that 23.6 eV is needed on average to create an electron/ion pair, and tha the recombination rate is 4%.

The output is `noise_capa_ecalendcap/elecNoise_ecalendcap.root`.


### Step 4

Create the noise map file that can be used in reconstruction.

```k4run noise_map.py --detector FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml --subdetectors ecale```

The output is `cellNoise_map_electronicsNoiseLevel_ecalE_ECalEndcapTurbine.root`.
