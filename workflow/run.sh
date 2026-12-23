#!/bin/bash
# run.sh
# run the ALLEGRO workflow with Snakemake, e.g. from run/:
#   ../ALLEGRO/workflow/run.sh [--htcondor] [targets] --configfile ../ALLEGRO/workflow/config/chain.yaml [snakemake options]
# The targets (files to produce) must come before the options that take several values (--configfile, --config,
# --resources, ...), which would otherwise read them as their values.
#
# Snakemake runs in a clean environment with the Python of .venv (created by setup.sh), and every
# job sets up the software stack with env.sh, so that this works the same from a fresh shell or from
# a shell where the Key4hep stack is already set up.
# By default the jobs run on the local machine (profiles/local), and the memory available to the jobs is
# limited to 90% of the memory of the machine, unless --resources is given.
# With --htcondor the jobs are submitted to HTCondor (profiles/htcondor, e.g. on lxplus), except the light ones
# (localrules in the Snakefile); the work area and the output directory must be on a file system shared with
# the batch nodes (e.g. AFS or EOS at CERN). See README.md.

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -x "$DIR/.venv/bin/snakemake" ]; then
    echo "Snakemake not found: run $DIR/setup.sh first"
    exit 1
fi

# --htcondor can be anywhere in the arguments (e.g. passed through run_all_chain.sh): it is removed from them
HTCONDOR=0
ARGS=()
for arg in "$@"; do
    if [ "$arg" = "--htcondor" ]; then
        HTCONDOR=1
    else
        ARGS+=("$arg")
    fi
done
set -- "${ARGS[@]}"

if (( HTCONDOR )); then
    if ! env -i PATH=/usr/bin:/bin "$DIR/.venv/bin/python" -c "import snakemake_executor_plugin_htcondor" 2> /dev/null; then
        echo "The HTCondor plugin of Snakemake is not installed in $DIR/.venv: recreate it with setup.sh"
        exit 1
    fi
    # ALLEGRO_WORKFLOW_HTCONDOR: the Snakefile adds the resources needed by the HTCondor plugin to the jobs
    OPTIONS=(--workflow-profile "$DIR/profiles/htcondor")
    EXTRA_ENV=(ALLEGRO_WORKFLOW_HTCONDOR=1 ${CONDOR_CONFIG:+CONDOR_CONFIG="$CONDOR_CONFIG"})
else
    OPTIONS=(--workflow-profile "$DIR/profiles/local")
    # memory of the jobs limited to 90% of that of the machine, unless --resources is given
    USER_RESOURCES=0
    for arg in "$@"; do
        case "$arg" in
            --resources|--resources=*|--res|--res=*) USER_RESOURCES=1 ;;
        esac
    done
    if (( ! USER_RESOURCES )); then
        MEM_MB=$(awk '/MemTotal/ {printf "%d", $2 * 0.9 / 1024}' /proc/meminfo)
        OPTIONS+=(--resources mem_mb="$MEM_MB")
    fi
    EXTRA_ENV=()
fi

exec env -i HOME="$HOME" USER="$USER" LOGNAME="${LOGNAME:-$USER}" TERM="${TERM:-dumb}" LANG="${LANG:-C.UTF-8}" \
    PATH=/usr/bin:/bin ${KRB5CCNAME:+KRB5CCNAME="$KRB5CCNAME"} ${X509_USER_PROXY:+X509_USER_PROXY="$X509_USER_PROXY"} \
    "${EXTRA_ENV[@]}" \
    "$DIR/.venv/bin/snakemake" --snakefile "$DIR/Snakefile" "$@" "${OPTIONS[@]}"
