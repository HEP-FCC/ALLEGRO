#!/usr/bin/env python
"""Copy the official ALLEGRO reconstruction scripts of FCC-config to a directory, keeping their relative
location (the steering file of each detector version imports ../ALLEGRO_common/run_digi_reco_common.py),
and optionally change the value of some constants of the common configuration: the calibration constants of
the ECAL barrel computed by the calibration chain (sampling fractions, upstream and downstream corrections),
then the constants given explicitly, which have precedence.

The constants are assignments inside a function of run_digi_reco_common.py: only the line of the
assignment is changed, keeping its indentation. Each constant must be assigned exactly once."""

import argparse
import json
import os
import shutil
import sys

# functions shared with the other steps that use the calibration constants (same directory as this script)
from calibration_constants import reco_constants, set_constants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fccconfig", default=os.environ.get("FCCCONFIG", ""), help="FCC-config/FCCee directory")
    parser.add_argument("--version", default="o1_v03", help="ALLEGRO detector version")
    parser.add_argument("--outdir", required=True, help="output directory")
    parser.add_argument("--constants", default="{}", help="JSON dictionary {name: value} of the constants to change")
    parser.add_argument("--sampling-fractions", help="SF.json with the sampling fractions of the ECAL barrel")
    parser.add_argument("--corrections", help="corr_params_1d.json with the upstream and downstream corrections")
    args = parser.parse_args()

    src = os.path.join(args.fccconfig, "FullSim", "ALLEGRO")
    for sub, name in [(f"ALLEGRO_{args.version}", "run_digi_reco.py"), ("ALLEGRO_common", "run_digi_reco_common.py")]:
        os.makedirs(os.path.join(args.outdir, sub), exist_ok=True)
        shutil.copyfile(os.path.join(src, sub, name), os.path.join(args.outdir, sub, name))

    common = os.path.join(args.outdir, "ALLEGRO_common", "run_digi_reco_common.py")
    try:
        constants = reco_constants(args.sampling_fractions, args.corrections)
        constants.update(json.loads(args.constants))
        if not constants:
            return 0
        with open(common) as f:
            text = f.read()
        text = set_constants(text, constants, common)
    except (OSError, KeyError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    with open(common, "w") as f:
        f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
