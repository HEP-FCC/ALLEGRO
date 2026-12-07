# BDT-based photonID for ALLEGRO ECAL barrel

## Description
Train and test a boosted decision tree for photon/pi0 separation with the ALLEGRO electromagnetic calorimeter.
The input features are read from the cluster shapeParameters array.
Code moved from https://gitlab.cern.ch:8443/gmarchio/fcc-lar-photonid

## Installation
```
source setup.sh
```

Note: the code reads the name of the variables in the shapeParameters array from the file metadata using the Key4hep
software: `getMetaData.sh` sets up the Key4hep nightlies from cvmfs (or uses the Key4hep environment saved by the caller
in `KEY4HEP_SAVED_PYTHONPATH` and `KEY4HEP_SAVED_LD_LIBRARY_PATH`) and runs `printMetaData.py`.

## Usage
In a fresh shell, setup the environment:
```
source env.sh
```

To train and test the BDT in a given energy range:
```
python train_BDT.py --emin 0 --emax 1000 --outdir inclusive --clusters EMBCaloClusters \
    --gamma <reconstructed photons>.root --pi0 <reconstructed pi0s>.root --device cpu
```
Several files can be given after `--gamma` and `--pi0`. The training runs on the GPU by default (`--device gpu`).
The events are split in training and test samples with a fixed seed (`--splitSeed`, default 12345), so that the
training is reproducible. The models are written in `<outdir>/models`: `bdt-photonid-weights-<clusters>.onnx` and
`bdt-photonid-settings-<clusters>.json` are the files read by the reconstruction (`PhotonIDTool`); the settings file
also contains information about the training (`trainingInfo`: command, input files, number of clusters, performance,
versions of the software and git commit of this code). The plots are written in `<outdir>/plots`.

To evaluate the photon ID on other reconstructed samples of photons and pi0s, independent of the training, with the
score computed in the reconstruction (`run_digi_reco.py --runPhotonID`, i.e. `PhotonIDTool`, which adds the shape
parameter `photonIDscore` to the collection `PhotonID<input clusters>`, e.g. `PhotonIDCalibratedEMBCaloClusters`):
```
python evaluate_pid.py --clusters EMBCaloClusters --gamma <reconstructed photons>.root \
    --pi0 <reconstructed pi0s>.root --outdir evaluation
```
As in the training, the leading cluster of each event is used (selected with `--emin`, `--emax` on its raw energy). The
script writes in `<outdir>/bdt-photonid-performance-<clusters>.json` the AUC and the ROC curve, the score thresholds
giving the photon efficiencies of `--efficiencies` (default 80, 90, 95%) with the corresponding pi0 efficiencies, and
the photon and pi0 efficiencies and the AUC in intervals of true energy (`--energyBins`, GeV); the plots (score, ROC
curve, efficiencies and AUC vs energy) are in `<outdir>/plots`.

The same script evaluates TRAPPIST (`--method trappist`), on samples reconstructed with
`--reconstructPi0s --runTRAPPIST`, e.g. the same as for the BDT, whose ROC curve can be drawn with that of TRAPPIST:
```
python evaluate_pid.py --method trappist --clusters EMBCaloClusters --gamma <reconstructed photons>.root \
    --pi0 <reconstructed pi0s>.root --outdir evaluation \
    --compare evaluation/bdt-photonid-performance-EMBCaloClusters.json
```
TRAPPIST is applied only to the clusters not paired into resolved pi0s by `PairCaloClustersPi0`: its score
(`ClusterTRAPPISTScore`, probability of a pi0) is read from `Unpaired<input clusters>WithScore`, and an event whose
leading cluster is in `Paired<input clusters>` counts as a pi0 identified by the pairing. The results
(`trappist-performance-<clusters>.json`, plots `trappist-eval-*`) are those of the chain pairing + TRAPPIST; the JSON
file also gives the numbers of events whose leading cluster is paired, and the AUC of the other events
(`aucNotPaired`), i.e. of TRAPPIST alone.

To compare the inclusive BDT and the 5 BDTs in 0-20, 20-40, 40-60, 60-80, 80-100 GeV ranges:
```
python compare.py
```

## Roadmap
1. Currently all input features are fed to the BDT. It would be nice to reduce the list keeping the same BDT performance
2. No optimisation has been performed of the training settings. This should be revisited
3. The performance have been studied on relatively small samples of photons and pi0s (100k each, 70% used for training, 30% for testing). They should be evaluated on more events
4. Some overtraining was seen in the studies on 100k photons and pi0 when splitting the samples in 5 cluster energy intervals (0-20, 20-40, 40-60, 60-80 and 80-100 GeV). The studies in the previous points should also try to address this issue.
5. Input settings (for BDT training, including also directory where input files are located) could be passed via command line through json file to be copied also in output directory in order to persist this important information

## WIP
Other files in the directory:
- optimise.py: attempt to choose by brute-force the variables to be included, by adding variables one-by-one and check improvement in AUC. Seems to give results similar to just picking the top-ranked variables from the training with all variables
- train2.py: copied from train_BDT.py with an added function to do hyperparameter optimisation. Unfortunately on XGBoost at some point the optimisation fails because the GPU memory is saturated. Not yet fixed, and latest developments in train_BDT.py not ported to train2.py.

## Author
Giovanni Marchiori (giovanni.marchiori@cern.ch)
