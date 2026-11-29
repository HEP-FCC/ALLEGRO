#!/bin/bash
# setup.sh
# create the Python virtual environment with Snakemake used by run.sh, with the plugin to submit the jobs to
# HTCondor (run.sh --htcondor)
#
# Snakemake runs in its own Python, independent of the Key4hep stack: the jobs
# start from a clean environment and set up the stack themselves (see run.sh).
# usage: ./setup.sh [python executable, default: LCG Python 3.13 on cvmfs]

cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON=${1:-/cvmfs/sft.cern.ch/lcg/releases/Python/3.13.11-41c2c/x86_64-el9-gcc15-opt/bin/python3}
SNAKEMAKE_VERSION=9.27.1
HTCONDOR_PLUGIN_VERSION=0.3.0

if [ ! -x "$PYTHON" ]; then
    echo "Python executable $PYTHON not found: pass a Python >= 3.11 as argument"
    exit 1
fi
if [ -d .venv ]; then
    echo "Virtual environment .venv already exists: remove it to recreate it"
    exit 1
fi

# use a clean environment, so that the venv does not pick up the Python of the Key4hep stack
env -i HOME="$HOME" PATH=/usr/bin:/bin "$PYTHON" -m venv .venv || exit 1
env -i HOME="$HOME" PATH=/usr/bin:/bin .venv/bin/pip install --quiet --upgrade pip || exit 1
env -i HOME="$HOME" PATH=/usr/bin:/bin .venv/bin/pip install --quiet "snakemake==${SNAKEMAKE_VERSION}" \
    "snakemake-executor-plugin-htcondor==${HTCONDOR_PLUGIN_VERSION}" || exit 1
echo "Installed $(.venv/bin/snakemake --version | head -1) in $(pwd)/.venv"
