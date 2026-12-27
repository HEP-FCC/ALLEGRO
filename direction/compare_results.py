#!/usr/bin/env python
# coding: utf-8

# Table of the angular resolution vs energy for several runs of
# s-shape-correction-2d.py (results/angular_resolution_<config>[_<runTag>].json),
# with the ratio to the first one, and the a/sqrt(E) (+) c fit parameters.
#
# Example:
#   python3 compare_results.py --config LArPb --tags ref_linw layers \
#       recentered_theta_ref recentered_theta_layers --metric q68

import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='LArPb')
    parser.add_argument('--tags', nargs='+', required=True,
                        help="runTags to compare, the first is the reference ('' for no tag)")
    parser.add_argument('--method', default='Neural network')
    parser.add_argument('--metric', choices=['gauss', 'q68'], default='q68')
    parser.add_argument('--resultsDir', default='results')
    args = parser.parse_args()

    key = {'gauss': '', 'q68': '_q68'}[args.metric]
    runs = {}
    energies = None
    for tag in args.tags:
        suffix = ('_' + tag) if tag else ''
        filename = os.path.join(args.resultsDir, f'angular_resolution_{args.config}{suffix}.json')
        if not os.path.exists(filename):
            print(f'missing: {filename}')
            continue
        with open(filename) as f:
            data = json.load(f)
        entry = data['methods'][args.method]
        if 'resolutions' + key not in entry:
            print(f'{filename}: no {args.metric} resolutions, rerun the evaluation')
            continue
        runs[tag or '(reference)'] = (data['energies'], entry)
    if not runs:
        return

    names = list(runs)
    width = max(12, max(len(n) for n in names) + 2)
    print(f'{args.config}, {args.method}, resolution [mrad] ({args.metric}); '
          f'in brackets the change with respect to {names[0]}')
    print(f'{"E [GeV]":>8s}' + ''.join(f'{n:>{width + 9}s}' for n in names))
    # runs may have different energies (e.g. 135/180 GeV only with highEnergy): rows
    # are all the energies, '-' where a run has none, change only if the first run has it
    values = {n: dict(zip(e, entry['resolutions' + key])) for n, (e, entry) in runs.items()}
    ref = values[names[0]]
    for energy in sorted(set().union(*values.values())):
        row = f'{energy:8g}'
        for n in names:
            if energy not in values[n]:
                row += f'{"-":>{width + 9}s}'
                continue
            value = values[n][energy]
            change = f'({100*(value/ref[energy] - 1):+5.1f}%)' if energy in ref else ' ' * 8
            row += f'{value:{width}.4f} {change}'
        print(row)
    print()
    for n in names:
        a, c = runs[n][1]['fitparams' + key]
        ea, ec = runs[n][1]['fitparams' + key + '_err']
        print(f'  {n:{width}s} a = {a:.3f} +- {ea:.3f}, c = {c:.4f} +- {ec:.4f}')


if __name__ == '__main__':
    main()
