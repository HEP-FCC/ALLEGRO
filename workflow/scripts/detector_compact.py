#!/usr/bin/env python
"""Write a copy of the compact file of a detector with another ECAL barrel: the references to the other files
(attributes ref="...", e.g. of <include> and <gdmlFile>) are made absolute, so that the copy can be anywhere, and
the include of the ECAL barrel of the detector (--ecal-barrel) is replaced by a copy of --replacement, written in the
same directory as the output together with a link to the DectDimensions.xml of the directory of the replaced ECAL
barrel (read by sampling_fractions/write_calibration_xml.py next to the ECAL barrel). The references with a variable
(e.g. ${DD4hepINSTALL}) and the absolute ones are kept. Fails if the detector does not include the ECAL barrel
exactly once."""

import argparse
import os
import re
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("detector", help="compact file of the detector (e.g. $K4GEO/.../ALLEGRO_o1_v03.xml)")
    parser.add_argument("--ecal-barrel", required=True, help="compact file of the ECAL barrel included by the detector")
    parser.add_argument("--replacement", required=True, help="compact file of the ECAL barrel to include instead")
    parser.add_argument("--output", required=True, help="compact file written")
    args = parser.parse_args()

    detdir = os.path.dirname(os.path.abspath(args.detector))
    ecal = os.path.realpath(args.ecal_barrel)
    dimensions = os.path.join(os.path.dirname(ecal), "DectDimensions.xml")
    for f in (args.detector, ecal, args.replacement, dimensions):
        if not os.path.isfile(f):
            sys.exit(f"ERROR: {f} not found")
    outdir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(outdir, exist_ok=True)
    # the ECAL barrel and the dimensions next to the output
    replacement = os.path.join(outdir, os.path.basename(args.replacement))
    if os.path.abspath(args.replacement) != replacement:
        shutil.copyfile(args.replacement, replacement)
    link = os.path.join(outdir, "DectDimensions.xml")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(dimensions, link)
    with open(args.detector) as f:
        text = f.read()

    replaced = []

    def absolute(m):
        ref = m.group(2)
        if ref.startswith("/") or "$" in ref:
            return m.group(0)
        path = os.path.normpath(os.path.join(detdir, ref))
        if os.path.realpath(path) == ecal:
            replaced.append(ref)
            path = replacement
        return f'{m.group(1)}"{path}"'

    # the comments are kept as they are (they may contain commented includes, e.g. of other versions)
    parts = re.split(r"(<!--.*?-->)", text, flags=re.S)
    parts = [p if p.startswith("<!--") else re.sub(r'(\bref\s*=\s*)"([^"]*)"', absolute, p) for p in parts]
    if len(replaced) != 1:
        sys.exit(f"ERROR: {args.detector} includes {len(replaced)} times {args.ecal_barrel} (expected once): set "
                 "calibration: ecal_barrel_xml to the ECAL barrel that it includes")

    with open(args.output, "w") as f:
        f.write("".join(parts))
    print(f"{args.output}: copy of {args.detector} with the ECAL barrel {replaced[0]} replaced by {replacement} "
          f"(copy of {args.replacement}); {link} -> {dimensions}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
