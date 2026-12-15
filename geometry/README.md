# Print ALLEGRO parameters from compact files

1. setup the nightly
2. select subdetectors to show/skip in `printConstants.py`
3. execute script: `python printConstants.py`


# Numbers of the geometry for the noise and the event display

`getGeometryNumbers.py` writes in a json file the numbers of the geometry of the detector (dimensions, layers, readout
segmentation) used by the scripts of the noise of the ECAL barrel (`noise_maps/create_capacitance_file_ecalbarrel.py`
and `noise_maps/create_noise_file_ecalbarrel.py`, with `--geometry`) and by the event display
[calodisplay](https://github.com/giovannimarchiori/calodisplay) (with `--constants`, or found automatically as
`<geometry>.constants.json` next to its geometry file). They are taken from the log of a dry run of ddsim (the ECAL
barrel as built by its detector constructor) and from the compact files loaded with DD4hep (constants and parameters of
the readout segmentations); the dry run can be the one that writes the GDML file of the detector, from which the
geometry of the event display is made. With the Key4hep environment set up:

```
ddsim --numberOfEvents 0 --enableGun --compactFile $K4GEO/FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml \
      --geometry.dumpGDML ALLEGRO_o1_v03.gdml --runType run > ALLEGRO_o1_v03_gdml.log 2>&1
python getGeometryNumbers.py --log ALLEGRO_o1_v03_gdml.log    # writes ALLEGRO_o1_v03.constants.json
```

The keys of the json file and their sources are described at the beginning of the script.


# Material scans

The amount of material (in radiation lengths, interaction lengths and cm) crossed by straight lines from the origin, as
a function of theta, for the whole detector, the tracker only (`--trackeronly`) or the ECAL only (`--ecalonly`), with
the Key4hep environment set up:

```
# scan with the MaterialScan service of k4SimGeant4 (navigation of TGeo), fast (seconds)
sed -e 's/#suffix/all/' -e 's/#etamax/2.7/' -e 's/#etabinning/0.1/' material_scan.py > material_scan_all.py
k4run material_scan_all.py [--trackeronly | --ecalonly]
# or: scan with the navigation of Geant4 (g4PolarAngleScan of DD4hep), slower (minutes)
python material_scan_g4.py [--trackeronly | --ecalonly] --etaMax 2.7 --output out_material_scan_all.root
# plots vs cos(theta) and vs theta, in plots/material
python material_plot_vs_theta.py --f out_material_scan_all.root --s _all -c 1.0
python material_plot_vs_theta.py --f out_material_scan_all.root --s _all -t 0.0
```

The scan of TGeo (`material_scan.py`) needs DD4hep with https://github.com/AIDASoft/DD4hep/pull/1753 (v01-40 or
later, or the Key4hep nightlies after 2026-12-10): with older versions it gets stuck in the gas of the drift chamber
(DCH_v2) and misses all the material behind it in the barrel (https://github.com/key4hep/k4geo/issues/496). With the
fix, it agrees with the scan of Geant4 (`material_scan_g4.py`, same output format) within about 1% for the whole
detector. `utils/run_all_chain.sh` (`doX0plots`) runs the scans and the plots of the three parts.


# ALLEGRO ECal barrel calculations and sketches

The code can be run standalone or with the key4hep stack setup
In the former case, the user has to setup a virtual environment.
In the latter, the nightly has to be setup.
Note that the features of the script that read the geometry parameter from k4geo can only be executed in the latter case.
Jupytext is used to sync Jupyter notebooks with python scripts

## Initial setup

If using the script without the key4hep stack, the first time, setup a virtualenv environment with:

```
source setup.sh
```

## Execution

For the standalone version, load the environment with
```
source env.sh
```
Otherwise, setup the nightly

Then, start jupyter:
```
jupyter-lab
```

Execute notebook <code>Barrel geometry calculations.ipynb</code>.

If using the standalone version: when done, deactivate the virtualenv environment with
```
deactivate
```

## Workflow
  - Edit only .ipynb files in Jupyter
  - Do not manually edit the .py corresponding to the .ipynb
  - Use jupytext --sync <file.ipynb> if files are out of sync
  - Commit both .ipynb and .py

