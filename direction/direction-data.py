#!/usr/bin/env python
# coding: utf-8

# Dataset for the regression of the photon direction (direction NN/CNN/GNN).
# Samples:
#  - 'surface': photons starting at r = 2110 mm with incidence angles
#    independent of the position (FCC-scripts/generate_displaced_photons.py
#    --mode surface), reconstructed with all the ECAL barrel cells saved
#    (ECalBarrelModuleThetaMergedPositioned);
#  - 'mix': second production, surface mode with start |z| < 2900 mm
#    (direction2_reconstruction, source 0) + vertex mode with vertices in
#    |z|, r < 500 mm (direction_vertex_reconstruction, source 1);
#  - 'origin': the discrete-energy samples with the vertex at the origin,
#    clusters_for_angle_recentered_theta (only the cells of the clusters
#    saved) or, with cellSource = 'all', clusters_for_angle_allcells (same
#    simulation and reconstruction, all the ECAL barrel cells saved).
# Cells (cellSource): 'all' = all the ECAL barrel cells, 'cluster' = the
# cells of the leading cluster (EMBCaloClusterCells, final 9x17 window).
#
# For each event:
#  - truth: start point and direction of the photon (MCParticles with
#    generatorStatus 1; in the surface sample the first entry is the dummy
#    status-4 parent), energy;
#  - leading sliding-window cluster (AugmentedEMBCaloClusters): energy and
#    position (5x11 position window, re-centred in theta);
#  - the cells within dTheta, dPhi < cellWindow of the leading cluster:
#    position, energy, layer, theta and module indices.
# Events without an EMB cluster are kept, with nan cluster quantities and no
# cells. Cells are stored flat, with the offsets of each event.
# Output: data/direction/<config>_<sample>[_clustercells].npz (not
# compressed, ~9 GB for 1M surface events with all cells).

import glob
import os
import time
import numpy as np
import uproot

from scurve_common import samples_dir, setting

#-----------------
# overall settings
#-----------------
# folder containing the samples paper_<config>/ (default: fullsim/run, for ALLEGRO in
# fullsim/ALLEGRO and the script run from direction/); option --samples-dir
samplesDir = samples_dir('../../run')
config = setting('config', 'LArPb')
sample = setting('sample', 'surface')  # 'surface', 'mix' or 'origin'
cellSource = setting('cellSource', 'all')  # 'all' or 'cluster'
originPattern = 'reconstruction_energy_*_thetaMinMax_40.0_140.0_particle_gamma.root'
# the 'all' and 'cluster' origin datasets must contain the same events (the origin
# test compares them event by event), so the cluster-cell one reads the same file
# names as the all-cell one (clusters_for_angle_recentered_theta also has 135/180 GeV)
# from the evaluation sample of the clusters (clusters_for_angle[_<sampleTag>], as
# in s-shape-correction-2d.py)
sampleTag = setting('sampleTag', 'recentered_theta')
originFiles = [os.path.basename(f) for f in sorted(glob.glob(f'{samplesDir}/paper_{config}/clusters_for_angle_allcells/{originPattern}'))]
inputFiles = {
    (config, 'surface', 'all'): [f'{samplesDir}/paper_{config}/direction_reconstruction/production_reconstruction_particle_gamma.root'],
    (config, 'surface', 'cluster'): [f'{samplesDir}/paper_{config}/direction_reconstruction/production_reconstruction_particle_gamma.root'],
    (config, 'mix', 'all'): [f'{samplesDir}/paper_{config}/{s}_reconstruction/production_reconstruction_particle_gamma.root' for s in ['direction2', 'direction_vertex']],
    (config, 'mix', 'cluster'): [f'{samplesDir}/paper_{config}/{s}_reconstruction/production_reconstruction_particle_gamma.root' for s in ['direction2', 'direction_vertex']],
    (config, 'origin', 'all'): [f'{samplesDir}/paper_{config}/clusters_for_angle_allcells/{f}' for f in originFiles],
    (config, 'origin', 'cluster'): [f'{samplesDir}/paper_{config}/clusters_for_angle{"_" + sampleTag if sampleTag else ""}/{f}' for f in originFiles],
}
outDir = 'data/direction/'
maxEvents = setting('maxEvents', None)  # None = all (per file)
chunkSize = setting('chunkSize', 50000)
cellWindow = setting('cellWindow', 0.25)  # rad, half width in theta and phi around the leading cluster

allCellsName = 'ECalBarrelModuleThetaMergedPositioned'
clusterCellsName = 'EMBCaloClusterCells'
clusterName = 'AugmentedEMBCaloClusters'
hitsName = f'_{clusterName}_hits'
# cellID: system:4,cryo:1,type:3,subtype:3,layer:8,module:11,theta:10
layerShift, layerBits = 11, 8
moduleShift, moduleBits = 19, 11
thetaShift, thetaBits = 30, 10


def field(cellID, shift, bits):
    return ((cellID >> np.uint64(shift)) & np.uint64((1 << bits) - 1)).astype(np.int16)


def main():
    os.makedirs(outDir, exist_ok=True)
    cellsName = allCellsName if cellSource == 'all' else clusterCellsName
    branches = ([f'MCParticles/MCParticles.{v}' for v in
                 ['generatorStatus', 'vertex.x', 'vertex.y', 'vertex.z',
                  'momentum.x', 'momentum.y', 'momentum.z']] +
                [f'{clusterName}/{clusterName}.{v}' for v in
                 ['energy', 'position.x', 'position.y', 'position.z', 'hits_begin', 'hits_end']] +
                [f'{cellsName}/{cellsName}.{v}' for v in
                 ['cellID', 'energy', 'position.x', 'position.y', 'position.z']])
    if cellSource == 'cluster':
        branches.append(f'{hitsName}/{hitsName}.index')

    truth = {k: [] for k in ['x0', 'y0', 'z0', 'px', 'py', 'pz', 'e']}
    cluster = {k: [] for k in ['e', 'x', 'y', 'z']}
    cells = {k: [] for k in ['x', 'y', 'z', 'e', 'layer', 'module', 'theta']}
    ncells, etot, source = [], [], []
    start = time.time()
    for iFile, filename in enumerate(inputFiles[(config, sample, cellSource)]):
        tree = uproot.open(filename)['events']
        nEvents = tree.num_entries if maxEvents is None else min(maxEvents, tree.num_entries)
        for arrays in tree.iterate(branches, entry_stop=nEvents, step_size=chunkSize, library='np'):
            def get(name):
                return arrays[name]
            status = get('MCParticles/MCParticles.generatorStatus')
            source += [iFile]*len(status)
            for i in range(len(status)):
                j = np.flatnonzero(status[i] == 1)[0]
                truth['x0'].append(get('MCParticles/MCParticles.vertex.x')[i][j])
                truth['y0'].append(get('MCParticles/MCParticles.vertex.y')[i][j])
                truth['z0'].append(get('MCParticles/MCParticles.vertex.z')[i][j])
                p = [get(f'MCParticles/MCParticles.momentum.{c}')[i][j] for c in 'xyz']
                truth['px'].append(p[0])
                truth['py'].append(p[1])
                truth['pz'].append(p[2])
                truth['e'].append(np.sqrt(p[0]**2 + p[1]**2 + p[2]**2))

                ecl = get(f'{clusterName}/{clusterName}.energy')[i]
                ce = get(f'{cellsName}/{cellsName}.energy')[i]
                if len(ecl) == 0:
                    for k in cluster:
                        cluster[k].append(np.nan)
                    ncells.append(0)
                    etot.append(ce.sum())
                    continue
                k = np.argmax(ecl)
                xc, yc, zc = [get(f'{clusterName}/{clusterName}.position.{c}')[i][k] for c in 'xyz']
                for name, v in zip(['e', 'x', 'y', 'z'], [ecl[k], xc, yc, zc]):
                    cluster[name].append(v)
                if cellSource == 'cluster':
                    # cells of the leading cluster
                    begin = get(f'{clusterName}/{clusterName}.hits_begin')[i][k]
                    end = get(f'{clusterName}/{clusterName}.hits_end')[i][k]
                    idx = get(f'{hitsName}/{hitsName}.index')[i][begin:end]
                else:
                    idx = slice(None)
                ce = ce[idx]
                etot.append(ce.sum())
                cx, cy, cz = [get(f'{cellsName}/{cellsName}.position.{c}')[i][idx] for c in 'xyz']
                dtheta = np.arctan2(np.hypot(cx, cy), cz) - np.arctan2(np.hypot(xc, yc), zc)
                dphi = np.angle(np.exp(1j*(np.arctan2(cy, cx) - np.arctan2(yc, xc))))
                sel = (np.abs(dtheta) < cellWindow) & (np.abs(dphi) < cellWindow)
                cid = get(f'{cellsName}/{cellsName}.cellID')[i][idx][sel]
                cells['x'].append(cx[sel])
                cells['y'].append(cy[sel])
                cells['z'].append(cz[sel])
                cells['e'].append(ce[sel])
                cells['layer'].append(field(cid, layerShift, layerBits).astype(np.int8))
                cells['module'].append(field(cid, moduleShift, moduleBits))
                cells['theta'].append(field(cid, thetaShift, thetaBits))
                ncells.append(int(sel.sum()))
            print(f'{filename.split("/")[-1]}: {len(ncells)} events, {time.time() - start:.0f} s', flush=True)

    out = {f'truth_{k}': np.array(v, dtype=np.float32) for k, v in truth.items()}
    out.update({f'cluster_{k}': np.array(v, dtype=np.float32) for k, v in cluster.items()})
    out['etot_cells'] = np.array(etot, dtype=np.float32)
    out['source'] = np.array(source, dtype=np.int8)   # index of the input file
    out['offsets'] = np.concatenate([[0], np.cumsum(ncells)]).astype(np.int64)
    dtypes = {'x': np.float32, 'y': np.float32, 'z': np.float32, 'e': np.float32,
              'layer': np.int8, 'module': np.int16, 'theta': np.int16}
    for k, v in cells.items():
        out[f'cell_{k}'] = np.concatenate(v).astype(dtypes[k]) if v else np.zeros(0, dtypes[k])
    outFile = f'{outDir}/{config}_{sample}{"_clustercells" if cellSource == "cluster" else ""}.npz'
    np.savez(outFile, **out)

    hasCells = np.diff(out['offsets']) > 0
    ecells = np.add.reduceat(out['cell_e'], out['offsets'][:-1][hasCells])
    print(f'Saved {outFile}: {len(ncells)} events, {len(out["cell_e"])} cells '
          f'(median {np.median(ncells):.0f}/event), {np.sum(~hasCells)} events without EMB cluster')
    print(f'Energy in the window / all cells read: median '
          f'{np.median(ecells/out["etot_cells"][hasCells]):.4f}, 1% quantile '
          f'{np.percentile(ecells/out["etot_cells"][hasCells], 1):.4f}')


if __name__ == '__main__':
    main()
