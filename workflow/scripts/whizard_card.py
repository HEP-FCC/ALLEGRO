#!/usr/bin/env python3
"""Write the Whizard input of a generation job: the card of the process (e.g. an official card of FCC-config), with
the number of events, the seed and the name of the output file of the job, and StdHep as output format.

The settings of the card for these values (e.g. n_events = 100000) are commented out, and those of the job are
written at the beginning of the card, before the processes are integrated and simulated."""

import argparse
import re
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("card", help="Whizard card (.sin)")
parser.add_argument("output", help="Whizard input of the job")
parser.add_argument("--events", type=int, required=True, help="number of events")
parser.add_argument("--seed", type=int, required=True, help="seed of the random numbers")
parser.add_argument("--sample", required=True, help="name of the event file, without extension (<sample>.stdhep)")
args = parser.parse_args()

OVERRIDDEN = re.compile(r"^\s*(n_events|seed|sample_format|\$sample|\$extension_stdhep)\s*=")

lines = open(args.card).read().splitlines()
active = [l.split("#")[0].split("!")[0] for l in lines]
# ddsim simulates the events as they are: the cards writing LHEF files, for a separate parton shower and
# hadronisation, cannot be used
for l in active:
    if re.match(r"^\s*sample_format\s*=", l) and "stdhep" not in l:
        sys.exit(f"ERROR: {args.card} writes the events in another format ({l.strip()}), for a separate parton "
                 "shower and hadronisation: only cards writing the final events in StdHep format can be used")

out = ["# settings of the job, written by the ALLEGRO workflow (scripts/whizard_card.py)",
       f"n_events = {args.events}",
       f"seed = {args.seed}",
       f'$sample = "{args.sample}"',
       "sample_format = stdhep",
       '$extension_stdhep = "stdhep"',
       ""]
out += [("# set by the workflow: " + l) if OVERRIDDEN.match(a) else l for l, a in zip(lines, active)]
with open(args.output, "w") as f:
    f.write("\n".join(out) + "\n")
