# Recipes to update the photon/pi0 identification algorithms

## Barrel

### BDT-based

A simple BDT-based photon/pi0 discrimination algorithm was developed in 2024 to perform photon/pi0 discrimination based on shower shape variables (inspired from ATLAS) calculated using the longitudinal and lateral (phi/theta) energy profile of the cluster (see initial presentation [here](https://indico.cern.ch/event/1430231/contributions/6022836/attachments/2884833/5055904/photon_ID_ALLEGRO_TongLi_240626.pdf]

The BDT is trained with LightGBM, and the model is converted to onnx. The shower shapes are calculated by the AugmentCaloCluster algorithm and the inference is run by the PhotonIDTool algorithm, both written at the same time of the development of the BDT code.

While the BDT is likely being phased out in favour of more advanced taggers, it is kept here since it provides a useful baseline and can be trained very quickly, so that it can still be used to e.g. assess performance differences across detector variations.

The code lives in the [bdt](https://github.com/HEP-FCC/ALLEGRO/tree/main/pi0_photon_identification/bdt) subfolder and the instructions are in the [README.md](https://github.com/HEP-FCC/ALLEGRO/tree/main/pi0_photon_identification/bdt/README.md) file there.

### Transformed-based (TRAPPIST)

A more avdanced algorithm, based on the transformed architecture, has been developed in 2026.

### Evaluation with the reconstruction (BDT and TRAPPIST)

`evaluate_pid.py` measures the performance of the photon ID on reconstructed samples of photons and pi0s, independent
of the training, with the score computed in the reconstruction: by the BDT (`--method bdt`, default) or by TRAPPIST
(`--method trappist`). It needs uproot, scikit-learn and matplotlib, e.g. the Python environment of `bdt/` (created
with `bdt/setup.sh`), and reads the names of the shape parameters from the metadata of the files with
`../utils/getMetaData.sh` (Key4hep). The functions shared with the other scripts of the MVAs are in
`../utils/mva_tools.py`.

BDT: samples reconstructed with the photon ID (`run_digi_reco.py --runPhotonID`, i.e. `PhotonIDTool`, which adds the
shape parameter `photonIDscore` to the collection `PhotonID<input clusters>`, e.g.
`PhotonIDCalibratedEMBCaloClusters`):
```
python evaluate_pid.py --clusters EMBCaloClusters --gamma <reconstructed photons>.root \
    --pi0 <reconstructed pi0s>.root --outdir evaluation
```
As in the training of the BDT, the leading cluster of each event is used (selected with `--emin`, `--emax` on its raw
energy). The script writes in `<outdir>/bdt-photonid-performance-<clusters>.json` the AUC and the ROC curve, the
score thresholds giving the photon efficiencies of `--efficiencies` (default 80, 90, 95%) with the corresponding pi0
efficiencies, and the photon and pi0 efficiencies and the AUC in intervals of true energy (`--energyBins`, GeV); the
plots (score, ROC curve, efficiencies and AUC vs energy) are in `<outdir>/plots`.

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

## Endcap
No dedicated photon identification algorithm develoep/trained yet (but should be fairly easy to adapt cell-based photon-ID algorithm to the endcap)
