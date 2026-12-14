#!/usr/bin/env python
#
# Particle gun with one particle per event from the origin, written as a HepMC3 ASCII file for ddsim
# (--inputFiles <file>.hepmc3). It is the particle gun of ddsim (--enableGun --gun.distribution uniform), with the
# momentum uniform in log(p) instead of p, which ddsim cannot do: the low energies are populated as much as the high
# ones (the same number of particles in each decade), e.g. for the training of the energy calibration and of the
# photon ID on a wide energy range.
#  - momentum: uniform in log(p) (default) or in p, in [momentumMin, momentumMax] (GeV), as --gun.momentumMin/Max;
#  - direction: cos(theta) uniform in [cos(thetaMax), cos(thetaMin)] (as --gun.distribution uniform of ddsim, i.e.
#    isotropic), phi uniform;
#  - the particle (status 1) has no parent: the DD4hep HepMC3 reader starts it at the origin, as the gun of ddsim.
#    In MCParticles of the ddsim output it is the only particle with generatorStatus 1 (the others are the
#    secondaries saved by Geant4).
#
# Used by runParallel.py --simprod (default, --logEnergy) and by the workflow (energy_distribution: log). Needs the Key4hep
# environment (pyHepMC3). Example:
#   python generate_particle_gun.py -n 10000 -o gamma.hepmc3 --seed 1 --pdg 22 --momentumMin 0.1 --momentumMax 105 \
#          --thetaMin 40 --thetaMax 140
#   ddsim --inputFiles gamma.hepmc3 --numberOfEvents 10000 --crossingAngleBoost 0 \
#         --compactFile $K4GEO/FCCee/ALLEGRO/compact/ALLEGRO_o1_v03/ALLEGRO_o1_v03.xml --outputFile gamma_sim.root

import argparse
import math
import random

from pyHepMC3 import HepMC3 as hm

# masses of the most common guns, GeV
MASSES = {22: 0., 11: 0.000511, 13: 0.10566, 111: 0.13498, 211: 0.13957, 321: 0.49368, 130: 0.49761, 2112: 0.93957,
          2212: 0.93827}


def main():
    parser = argparse.ArgumentParser(description='Particle gun from the origin with momentum uniform in log(p) (HepMC3 output)')
    parser.add_argument('-n', '--nEvents', type=int, default=1000, help='number of events')
    parser.add_argument('-o', '--output', default='particle_gun.hepmc3', help='output HepMC3 ASCII file')
    parser.add_argument('--seed', type=int, default=1, help='random seed')
    parser.add_argument('--pdg', type=int, default=22, help='PDG code of the particle')
    parser.add_argument('--momentumMin', type=float, default=0.1, help='minimum momentum [GeV]')
    parser.add_argument('--momentumMax', type=float, default=100., help='maximum momentum [GeV]')
    parser.add_argument('--linearMomentum', action='store_true', help='momentum uniform in p instead of log(p)')
    parser.add_argument('--thetaMin', type=float, default=0., help='minimum polar angle [degrees]')
    parser.add_argument('--thetaMax', type=float, default=180., help='maximum polar angle [degrees]')
    args = parser.parse_args()

    if abs(args.pdg) not in MASSES:
        parser.error(f'unknown mass for PDG {args.pdg}')
    if not 0 < args.momentumMin <= args.momentumMax:
        parser.error('the momenta must be positive, with momentumMin <= momentumMax')
    if not 0 <= args.thetaMin <= args.thetaMax <= 180:
        parser.error('the angles must be in [0, 180] degrees, with thetaMin <= thetaMax')
    mass = MASSES[abs(args.pdg)]
    cosMin, cosMax = math.cos(math.radians(args.thetaMax)), math.cos(math.radians(args.thetaMin))
    logMin, logMax = math.log(args.momentumMin), math.log(args.momentumMax)

    rng = random.Random(args.seed)
    writer = hm.WriterAscii(args.output)
    for ievt in range(args.nEvents):
        if args.linearMomentum:
            p = rng.uniform(args.momentumMin, args.momentumMax)
        else:
            p = math.exp(rng.uniform(logMin, logMax))
        cosTheta = rng.uniform(cosMin, cosMax)
        sinTheta = math.sqrt(max(1. - cosTheta*cosTheta, 0.))
        phi = rng.uniform(-math.pi, math.pi)

        event = hm.GenEvent(hm.Units.GEV, hm.Units.MM)
        event.set_event_number(ievt)
        momentum = hm.FourVector(p*sinTheta*math.cos(phi), p*sinTheta*math.sin(phi), p*cosTheta, math.sqrt(p*p + mass*mass))
        particle = hm.GenParticle(momentum, args.pdg, 1)
        particle.set_generated_mass(mass)
        event.add_particle(particle)
        writer.write_event(event)
    writer.close()
    print(f'Wrote {args.nEvents} events to {args.output}')


if __name__ == '__main__':
    main()
