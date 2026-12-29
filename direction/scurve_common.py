# coding: utf-8

# Geometry and input reading shared by the S-curve and direction studies
# (s-shape-layers.py, s-shape-decomposition.py, ...).

import glob
import os
import re
import uproot
import awkward as ak
import numpy as np

# Theta segmentation, from ECalBarrel_thetamodulemerged.xml (readout
# ECalBarrelModuleThetaMerged):
#   grid_size_theta="0.009817477/4" offset_theta="0.5902785"
#   mergedCells_Theta="4 1 4 4 4 4 4 4 4 4 4"
# In DD4hep, binToPosition(bin) = bin*gridSize + offset, i.e. offset_theta
# is the CENTRE of fine cell 0, so fine-cell edges are at
# offset + (k - 1/2)*gridSize. A merged cell groups fine cells
# 4n..4n+3 (FCCSWGridModuleThetaMerged_k4geo::cellID), so its edges are at
# offset - gridSize/2 + 4n*gridSize.
gridSizeTheta = 0.009817477/4
offsetTheta = 0.5902785
mergedCellsTheta = [4, 1, 4, 4, 4, 4, 4, 4, 4, 4, 4]
nLayers = len(mergedCellsTheta)
# reference cell width (that of the layers with 4 merged cells), used
# for the full cluster theta
cellWidth = 4*gridSizeTheta

# Radial boundaries of the ECAL barrel layers [mm], as printed by
# ECalBarrel_NobleLiquid_InclinedTrapezoids_o1_v03 in the simulation.
# Cell positions are at the layer mid-radius. The LKrW geometry differs
# only in gap/absorber thicknesses and materials, the layer boundaries are
# the same (checked in the simulation log and with the data).
_edges = 10*np.array([217.280000, 218.783254, 221.888963, 225.147378,
                      228.561062, 232.152074, 235.913563, 239.868292,
                      244.019432, 248.390849, 252.986096, 257.829996])
layerRadiusEdges = {
    'LArPb': _edges,
    'LKrW': _edges,
}


def layer_mid_radii(config):
    """Mid-radius of each layer [mm], or None if not known for config."""
    if config not in layerRadiusEdges:
        return None
    edges = layerRadiusEdges[config]
    return 0.5*(edges[:-1] + edges[1:])


# input files
treeName = 'events'
clusters = 'AugmentedEMBCaloClusters'
# The samples of each detector are in <samplesDir>/paper_<config>/. samplesDir
# is a setting at the top of the scripts that read the samples, which the
# command line option --samples-dir overrides (samples_dir()).
trainingDirs = {
    'LKrW': 'paper_LKrW/training_reconstruction_big2/',
    'LArPb': 'paper_LArPb/training_reconstruction_big/',
}
evaluationDirs = {
    'LKrW': 'paper_LKrW/clusters_for_angle/',
    'LArPb': 'paper_LArPb/clusters_for_angle/',
}
trainingFile = 'production_reconstruction_particle_gamma.root'
evaluationPattern = 'reconstruction_energy_*_thetaMinMax_40.0_140.0_particle_gamma.root'


def position_in_cell(theta, nmerged):
    """
    Position inside the cell, in units of the cell width, in [-0.5, 0.5)
    with 0 at the cell centre, for a layer with nmerged fine cells per
    cell: edges at offsetTheta - gridSizeTheta/2 + k*nmerged*gridSizeTheta.
    """
    width = nmerged*gridSizeTheta
    return np.mod((theta - (offsetTheta - 0.5*gridSizeTheta))/width, 1.0) - 0.5


# Command line of the scripts. The scripts are configured by the settings block at the top of the file; the settings
# written there as
#     name = setting('name', default)
# can also be given on the command line, with --set NAME=VALUE (repeated), VALUE being a Python literal (a text that
# is not a literal is taken as a string), e.g.
#     python3 s-shape-correction-2d.py --set config=LArPb --set runTag=test --set "nn_features=['nu_sincos', 'logE']"
# so that a workflow can run them without editing them. The settings computed from them (e.g. file names) use the
# values of the command line. --samples-dir is the folder of the samples (samples_dir()). Only the names of the
# settings read with setting() in the script are accepted.
_commandLine = None


def _parse_command_line():
    """--samples-dir and the --set values of the command line (parsed once)"""
    global _commandLine
    if _commandLine is None:
        import argparse
        import ast
        import sys
        # the settings of the script: the names read with setting('<name>', ...) in its source
        with open(sys.argv[0]) as script:
            known = set(re.findall(r"""setting\(\s*['"](\w+)['"]""", script.read()))
        parser = argparse.ArgumentParser(
            description='The settings are at the top of the script: those read with setting() can be changed '
                        'with --set NAME=VALUE.',
            epilog='settings of this script: ' + (', '.join(sorted(known)) or 'none'))
        parser.add_argument('--samples-dir', default=None,
                            help='folder containing the sample folders paper_<config>/ (default: the setting '
                                 'samplesDir of the script)')
        parser.add_argument('--set', action='append', default=[], metavar='NAME=VALUE',
                            help='value of a setting (Python literal, or a string), repeated for several settings')
        args = parser.parse_args()
        values = {}
        for item in args.set:
            name, sep, text = item.partition('=')
            if not sep or not name.strip():
                parser.error(f'--set {item}: expected NAME=VALUE')
            try:
                values[name.strip()] = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                values[name.strip()] = text
        unknown = sorted(set(values) - known)
        if unknown:
            parser.error(f'unknown settings {unknown} (the settings of this script are {sorted(known)})')
        _commandLine = (args.samples_dir, values)
    return _commandLine


def setting(name, default):
    """Value of the setting name: that of the command line (--set name=value) if given, otherwise default"""
    values = _parse_command_line()[1]
    if name in values:
        print(f'setting {name} = {values[name]!r} (command line)')
        return values[name]
    return default


def samples_dir(default):
    """
    Folder containing the sample folders paper_<config>/: the command line
    option --samples-dir if given, otherwise `default` (the setting samplesDir
    at the top of the script).
    """
    folder = _parse_command_line()[0]
    return default if folder is None else folder


def input_files(config, sample, sampleTag='', highEnergy=False, samplesDir='.'):
    """
    'training'   : continuous-energy sample used to train the corrections
    'evaluation' : all discrete-energy samples (reconstruction_energy_*.root)
                   used to evaluate them, sorted by energy
    sampleTag: suffix of the sample directories, e.g. 'recentered_theta' for
    the samples reconstructed with the re-centred position window ('' for
    the standard ones)
    highEnergy: training sample up to 200 GeV (training_reconstruction_0to200,
    made by fullsim/run/angle_highE_production.sh) instead of 105 GeV
    samplesDir: folder containing the sample folders paper_<config>/
    """
    if config not in trainingDirs:
        raise ValueError(f'Invalid config: {config}')
    suffix = ('_' + sampleTag + '/') if sampleTag else '/'
    if sample == 'training':
        trainingDir = trainingDirs[config]
        if highEnergy:
            trainingDir = trainingDir.rsplit('training_reconstruction', 1)[0] + 'training_reconstruction_0to200/'
        files = [os.path.join(samplesDir, trainingDir.rstrip('/') + suffix + trainingFile)]
    elif sample == 'evaluation':
        # sorted by energy (MeV in the file name)
        files = sorted(
            glob.glob(os.path.join(samplesDir, evaluationDirs[config].rstrip('/') + suffix + evaluationPattern)),
            key=lambda f: int(re.search(r'energy_(\d+)_', f).group(1)))
    else:
        raise ValueError(f'Invalid sample: {sample}')
    if not files:
        raise RuntimeError(f'No input files found for {config} {sample} in {samplesDir}')
    return files


# properties of the sliding-window clustering, of its tower tool and of
# AugmentClustersFCCee that determine the cluster and layer positions
swProperties = ['nThetaWindow', 'nPhiWindow', 'nThetaPosition', 'nPhiPosition',
                'nThetaDuplicates', 'nPhiDuplicates', 'nThetaFinal', 'nPhiFinal',
                'energyThreshold', 'energyThresholdFraction', 'ellipse',
                'energySharingCorrection', 'recentrePositionWindow',
                'recentrePositionWindowInPhi', 'maxRecentringIterations']
# defaults of the properties added after some samples were made (their
# absence means the behaviour of the default)
swDefaults = {'recentrePositionWindow': False, 'recentrePositionWindowInPhi': False,
              'maxRecentringIterations': 3}
towerToolProperties = ['deltaThetaTower', 'deltaPhiTower', 'cells']
augmentProperties = ['systemIDs', 'readoutNames', 'thetaRecalcWeights']


def reconstruction_settings(filename, collection=clusters):
    """
    Settings of the reconstruction of the clusters in `collection` (output of
    AugmentClustersFCCee), from the Gaudi options stored by k4FWCore in the
    configuration_metadata tree: the algorithm producing the input clusters
    of the Augment step (type, name and properties), its tower tool, the
    Augment properties and the key4hep stacks. Merged files have one entry per
    job: the settings must be the same in all of them, the key4hep stack may
    differ (e.g. samples extended later with a newer nightly).
    """
    import ast

    def value(text):
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text

    meta = uproot.open(filename)['configuration_metadata'].arrays(
        ['GPStringKeys', 'GPStringValues'], library='np')
    settings = None
    stacks = set()
    for keys, values in zip(meta['GPStringKeys'], meta['GPStringValues']):
        keys = list(keys)
        options = {}
        for line in values[keys.index('gaudiConfigOptions')]:
            name, _, text = line.strip().partition(' = ')
            options[name] = value(text.strip('"'))
        types = dict(reversed(member.split('/')) for member in options['k4FWCore__Algs.Members'])

        def find(prop, target):
            names = [n.rsplit('.', 1)[0] for n, v in options.items() if n.endswith('.' + prop) and v == target]
            if len(names) != 1:
                raise RuntimeError(f'{filename}: {len(names)} algorithms with {prop} = {target}')
            return names[0]

        augment = find('outClusters', collection)
        clustering = find('clusters', options[augment + '.inClusters'])
        towerTool = 'ToolSvc.' + options[clustering + '.towerTool'].split('/')[1]
        entry = {
            'collection': collection,
            'clustering': {'type': types[clustering], 'name': clustering,
                           'properties': {p: options.get(f'{clustering}.{p}', swDefaults.get(p))
                                          for p in swProperties}},
            'tower_tool': {'name': towerTool.split('.', 1)[1],
                           'properties': {p: options[f'{towerTool}.{p}'] for p in towerToolProperties}},
            'augment': {'type': types[augment], 'name': augment,
                        'properties': {p: options[f'{augment}.{p}'] for p in augmentProperties}},
        }
        stacks.add(str(values[keys.index('key4hepstack')][0]))
        if settings is None:
            settings = entry
        elif entry != settings:
            raise RuntimeError(f'{filename}: the reconstruction settings differ between the merged jobs')
    settings['key4hep_stacks'] = sorted(stacks)
    return settings


def read_sample(filename, maxEvents=None):
    """
    Read one file and return, for the most energetic cluster of each event
    with clusters: true momentum, theta and phi, cluster energy, theta, phi
    and transverse radius, the shape parameters (one row per cluster) and their
    names.
    """
    print('Reading file %s' % filename)
    with uproot.open(filename) as file:

        # names of the shape parameters, to locate the per-layer quantities
        meta = file['metadata'].arrays(['GPStringKeys', 'GPStringValues'],
                                       library='np', entry_stop=1)
        keys = list(meta['GPStringKeys'][0])
        names = list(
            meta['GPStringValues'][0][keys.index(clusters + '__shapeParameterNames')]
        )

        arr = file[treeName].arrays(
            [
                'MCParticles/MCParticles.momentum.x',
                'MCParticles/MCParticles.momentum.y',
                'MCParticles/MCParticles.momentum.z',
                f'{clusters}/{clusters}.energy',
                f'{clusters}/{clusters}.position.x',
                f'{clusters}/{clusters}.position.y',
                f'{clusters}/{clusters}.position.z',
                f'_{clusters}_shapeParameters',
            ],
            library='ak', entry_stop=maxEvents)

    nentries = len(arr)

    # keep the most energetic cluster of each event
    e_all = arr[f'{clusters}/{clusters}.energy']
    has_cluster = ak.to_numpy(ak.num(e_all)) > 0
    arr = arr[has_cluster]
    e_all = e_all[has_cluster]
    imax = ak.argmax(e_all, axis=1, keepdims=True)
    print('  entries: %d, with clusters: %d' % (nentries, len(arr)))

    def first(name):
        return ak.to_numpy(arr[name][:, 0])

    px = first('MCParticles/MCParticles.momentum.x')
    py = first('MCParticles/MCParticles.momentum.y')
    pz = first('MCParticles/MCParticles.momentum.z')

    def leading(name):
        # imax has an option type, so to_numpy returns a masked array; every
        # event here has a cluster, so nothing is masked
        return np.ma.getdata(ak.to_numpy(ak.flatten(arr[name][imax])))

    x_cl = leading(f'{clusters}/{clusters}.position.x')
    y_cl = leading(f'{clusters}/{clusters}.position.y')
    z_cl = leading(f'{clusters}/{clusters}.position.z')

    # shape parameters of the leading cluster: the flat per-event vector
    # holds len(names) values per cluster, in cluster order
    sp_jagged = arr[f'_{clusters}_shapeParameters']
    sp_flat = ak.to_numpy(ak.flatten(sp_jagged))
    event_start = np.concatenate(([0], np.cumsum(ak.to_numpy(ak.num(sp_jagged)))[:-1]))
    cluster_start = event_start + np.ma.getdata(ak.to_numpy(ak.flatten(imax)))*len(names)
    sp = sp_flat[cluster_start[:, None] + np.arange(len(names))[None, :]]

    return {
        'p_part': np.sqrt(px**2 + py**2 + pz**2),
        'theta_part': np.arctan2(np.hypot(px, py), pz),
        'e_cl': leading(f'{clusters}/{clusters}.energy'),
        'theta_cl': np.arctan2(np.hypot(x_cl, y_cl), z_cl),
        'phi_part': np.arctan2(py, px),
        'phi_cl': np.arctan2(y_cl, x_cl),
        'r_cl': np.hypot(x_cl, y_cl),
        'sp': sp,
    }, names


class Sample:
    """
    All input files of a sample merged. Arrays are attributes (p_part,
    theta_part, e_cl, theta_cl, r_cl, sp); param(name) returns one shape
    parameter.
    """

    def __init__(self, files, maxEvents=None):
        parts = []
        self.paramNames = None
        for filename in files:
            data, names = read_sample(filename, maxEvents)
            if self.paramNames is None:
                self.paramNames = names
            elif names != self.paramNames:
                raise RuntimeError(f'Shape parameters in {filename} differ from '
                                   f'those in {files[0]}')
            parts.append(data)
        for key in parts[0]:
            setattr(self, key, np.concatenate([d[key] for d in parts]))
        print('Total clusters: %d' % len(self.theta_cl))

    def param(self, name):
        return self.sp[:, self.paramNames.index(name)]


# ============================================================
# Cluster cells (EMBCaloClusterCells) and sliding-window towers
# ============================================================

cells = 'EMBCaloClusterCells'
# towers of the sliding-window clustering (CaloTowerToolFCCee):
# idTheta = floor((pi - theta)/cellWidth), idPhi = floor((phi + pi)/dPhiTower)
dPhiTower = 2*2*np.pi/1536
nPhiTower = int(round(2*np.pi/dPhiTower))


def theta_of(x, y, z):
    return np.arctan2(np.hypot(x, y), z)


# tower indices, kept as floats so that they work on numpy and awkward arrays
def tower_theta(theta):
    return np.floor((np.pi - theta)/cellWidth)


def tower_phi(phi):
    return np.floor((phi + np.pi)/dPhiTower)


def read_cluster_cells(filename, maxEvents=None, with_phi=False):
    """
    Leading cluster of each event with clusters: true theta (and phi if
    with_phi), cluster position, and the energy and position of its cells
    (jagged arrays).
    """
    print('Reading file %s' % filename)
    with uproot.open(filename) as file:
        arr = file['events'].arrays(
            ['MCParticles/MCParticles.momentum.x',
             'MCParticles/MCParticles.momentum.y',
             'MCParticles/MCParticles.momentum.z',
             f'{clusters}/{clusters}.energy',
             f'{clusters}/{clusters}.position.x',
             f'{clusters}/{clusters}.position.y',
             f'{clusters}/{clusters}.position.z',
             f'{clusters}/{clusters}.hits_begin',
             f'{clusters}/{clusters}.hits_end',
             f'_{clusters}_hits/_{clusters}_hits.index',
             f'{cells}/{cells}.energy',
             f'{cells}/{cells}.position.x',
             f'{cells}/{cells}.position.y',
             f'{cells}/{cells}.position.z'],
            library='ak', entry_stop=maxEvents)

    arr = arr[ak.num(arr[f'{clusters}/{clusters}.energy']) > 0]
    imax = ak.argmax(arr[f'{clusters}/{clusters}.energy'], axis=1, keepdims=True)

    def leading(name):
        return np.ma.getdata(ak.to_numpy(ak.flatten(arr[name][imax])))

    X = leading(f'{clusters}/{clusters}.position.x')
    Y = leading(f'{clusters}/{clusters}.position.y')
    Z = leading(f'{clusters}/{clusters}.position.z')
    begin = leading(f'{clusters}/{clusters}.hits_begin')
    end = leading(f'{clusters}/{clusters}.hits_end')

    # cells of the leading cluster
    hits = arr[f'_{clusters}_hits/_{clusters}_hits.index']
    local = ak.local_index(hits, axis=1)
    hits = hits[(local >= begin[:, None]) & (local < end[:, None])]
    ce = arr[f'{cells}/{cells}.energy'][hits]
    cx = arr[f'{cells}/{cells}.position.x'][hits]
    cy = arr[f'{cells}/{cells}.position.y'][hits]
    cz = arr[f'{cells}/{cells}.position.z'][hits]

    px = ak.to_numpy(arr['MCParticles/MCParticles.momentum.x'][:, 0])
    py = ak.to_numpy(arr['MCParticles/MCParticles.momentum.y'][:, 0])
    pz = ak.to_numpy(arr['MCParticles/MCParticles.momentum.z'][:, 0])
    truth = theta_of(px, py, pz)
    if with_phi:
        truth = (truth, np.arctan2(py, px))
    return truth, (X, Y, Z), (ce, cx, cy, cz)


def barycentre(cell_arrays, mask):
    """Energy-weighted (x, y, z) mean of the cells selected by mask."""
    ce, cx, cy, cz = cell_arrays
    e = ce[mask]
    esum = ak.to_numpy(ak.sum(e, axis=1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return (ak.to_numpy(ak.sum(e*cx[mask], axis=1))/esum,
                ak.to_numpy(ak.sum(e*cy[mask], axis=1))/esum,
                ak.to_numpy(ak.sum(e*cz[mask], axis=1))/esum)


def window_mask(ct, cp, t0, p0, nT, nP):
    """Cells in the nT x nP tower window centred on towers (t0, p0)."""
    dphi = (cp - p0[:, None] + nPhiTower//2) % nPhiTower - nPhiTower//2
    return (abs(ct - t0[:, None]) <= nT//2) & (abs(dphi) <= nP//2)
