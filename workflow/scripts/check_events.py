#!/usr/bin/env python
"""Check that a ROOT file produced by ddsim or k4run has the expected number of events, or, without the number
of events, only that the file can be read and is not empty (e.g. a file of histograms).
usage: check_events.py <file> [<number of events>]"""

import sys

import ROOT


def main():
    fname = sys.argv[1]
    f = ROOT.TFile.Open(fname)
    if len(sys.argv) < 3:
        # TestBit(kRecovered): the file was not closed properly, and ROOT recovered what it could
        if not f or f.IsZombie() or f.TestBit(ROOT.TFile.kRecovered) or f.GetNkeys() == 0:
            print(f"ERROR: {fname} cannot be read, is incomplete or is empty")
            return 1
        print(f"OK: {fname} has {f.GetNkeys()} objects")
        return 0
    expected = int(sys.argv[2])
    tree = f.Get("events") if f and not f.IsZombie() else None
    if not tree:
        print(f"ERROR: cannot read the events tree of {fname}")
        return 1
    n = tree.GetEntries()
    if n != expected:
        print(f"ERROR: {fname} has {n} events, expected {expected}")
        return 1
    print(f"OK: {fname} has {n} events")
    return 0


if __name__ == "__main__":
    sys.exit(main())
