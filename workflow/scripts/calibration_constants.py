#!/usr/bin/env python
"""Calibration constants of the ECAL barrel computed by the workflow: read them from the files of the calibration
chain (SF.json of plot_samplingFraction.py, corr_params_1d.json of cec_derive1), and set them in a script.

The constants of a script are assignments (name = value) on one line: only that line is changed, keeping its
indentation. Each constant must be assigned exactly once (commented lines do not count).

usage: calibration_constants.py print-sf <SF.json>                 sampling fractions, separated by spaces
       calibration_constants.py print-corrections <corr_params_1d.json>
       calibration_constants.py set-sf <script> <copy> --name <constant> --sf <SF.json>
                                                                   copy of a script with the sampling fractions"""

import argparse
import json
import re
import sys

# parameters of the upstream and of the downstream correction, in the order of the reconstruction
CORRECTION_PARAMETERS = "abcdef"


def read_sampling_fractions(fname):
    """Sampling fractions of the layers of the ECAL barrel"""
    with open(fname) as f:
        fractions = [float(x) for x in json.load(f)["SF"]]
    if not fractions:
        raise ValueError(f"no sampling fraction in {fname}")
    return fractions


def read_corrections(fname):
    """Parameters {"upstream": [a, ..., f], "downstream": [a, ..., f]} of the upstream and downstream corrections"""
    with open(fname) as f:
        params = json.load(f)["corr_params"]
    corrections = {}
    for kind in ("upstream", "downstream"):
        values = {p["name"]: float(p["value"]) for p in params if p["type"] == kind}
        missing = [name for name in CORRECTION_PARAMETERS if name not in values]
        if missing:
            # cec_derive1 skips, with a warning, the parameters with less than three energy points
            raise ValueError(f"parameters {', '.join(missing)} of the {kind} correction missing in {fname}")
        corrections[kind] = [values[name] for name in CORRECTION_PARAMETERS]
    return corrections


def reco_constants(sampling_fractions=None, corrections=None):
    """Constants of run_digi_reco_common.py from the files of the calibration chain (as prepareRecoScripts of
    runParallel.py)"""
    constants = {}
    if sampling_fractions:
        constants["ecalBarrelSamplingFraction"] = read_sampling_fractions(sampling_fractions)
    if corrections:
        values = read_corrections(corrections)
        constants["ecalBarrelUpstreamParameters"] = [values["upstream"]]
        constants["ecalBarrelDownstreamParameters"] = [values["downstream"]]
    return constants


def set_constants(text, constants, fname="the script"):
    """Text of a script with the values of some constants {name: value} replaced"""
    for name, value in constants.items():
        pattern = re.compile(rf"^(\s*){re.escape(name)} = .*$", re.MULTILINE)
        text, n = pattern.subn(lambda m: f"{m.group(1)}{name} = {value!r}", text)
        if n != 1:
            raise ValueError(f"constant {name} is assigned {n} times in {fname} (expected once)")
        print(f"{name} = {value!r}")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("print-sf")
    p.add_argument("json")
    p = sub.add_parser("print-corrections")
    p.add_argument("json")
    p = sub.add_parser("set-sf")
    p.add_argument("script")
    p.add_argument("copy")
    p.add_argument("--name", required=True, help="name of the constant with the sampling fractions")
    p.add_argument("--sf", required=True, help="SF.json")
    args = parser.parse_args()

    try:
        if args.command == "print-sf":
            print(" ".join(repr(x) for x in read_sampling_fractions(args.json)))
        elif args.command == "print-corrections":
            for kind, values in read_corrections(args.json).items():
                print(kind, values)
        else:
            with open(args.script) as f:
                text = f.read()
            text = set_constants(text, {args.name: read_sampling_fractions(args.sf)}, args.script)
            with open(args.copy, "w") as f:
                f.write(text)
    except (OSError, KeyError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
