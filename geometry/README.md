# Print ALLEGRO parameters from compact files

1. setup the nightly
2. select subdetectors to show/skip in `printConstants.py`
3. execute script: `python printConstants.py`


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

The navigation of TGeo cannot cross the layers of the drift chamber (DCH_v2): the scan of TGeo would miss all the
material behind it in the barrel (https://github.com/key4hep/k4geo/issues/496). `material_scan.py` therefore builds
the drift chamber without its layers (`buildLayers="False"`, in temporary copies of the compact files): only the
material of its wires is then missing (0.0014 X0 at 90 degrees, about 3% of the material of the tracker), and the
rest agrees with the scan of Geant4 within about 1%. `material_scan_g4.py` scans the complete geometry, and writes the
same output format. `utils/run_all_chain.sh` (`doX0plots`) runs the scans and the plots of the three parts.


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

