#!/bin/bash
# status.sh
# status of a run of the workflow, from its Snakemake log: number of jobs of each rule done, running, waiting and
# failed, and the list of the failed jobs with their log files. It can be used while the workflow is running.
#
# usage, from the directory where the workflow was run (e.g. run/):
#   ../ALLEGRO/workflow/status.sh [-r] [log file]
# - log file: the log of Snakemake, by default the last one in .snakemake/log/ of the current directory (the same
#   content as the output of run.sh, or as $runname/log/workflow.log of run_all_chain.sh);
# - -r: also list the running jobs.
#
# Waiting jobs are those not started yet: on the local machine they wait for free cores or for the outputs of the jobs
# they depend on; with HTCondor, the jobs submitted but not yet running on a batch node are counted as running here
# (see condor_q, whose summary is printed at the end when the jobs were submitted to HTCondor).
# A failed job that Snakemake submits again (retries in the profile) is counted again as waiting or running.

listRunning=0
if [ "$1" = "-r" ]; then
    listRunning=1
    shift
fi

if [ $# -gt 0 ]; then
    log="$1"
else
    log=$(ls -t .snakemake/log/*.snakemake.log 2> /dev/null | head -n 1)
    if [ -z "$log" ]; then
        echo "No Snakemake log found in $PWD/.snakemake/log: run the script from the directory where the workflow was"
        echo "run, or give the log file as argument"
        exit 1
    fi
fi
if [ ! -f "$log" ]; then
    echo "File $log not found"
    exit 1
fi
echo "Log: $log ($(date -r "$log" '+last modified %Y-%m-%d %H:%M:%S'))"

# state of the workflow: ended (Snakemake prints the path of the complete log at the end, also after errors), running
# (lock files in .snakemake/locks of the directory of the log), or stopped without ending (e.g. killed)
if grep -q '^Complete log' "$log"; then
    state="ended"
elif [ -n "$(ls -A "$(dirname "$log")/../locks" 2> /dev/null)" ] || [ -n "$(ls -A .snakemake/locks 2> /dev/null)" ]; then
    state="running"
else
    state="stopped (no lock in .snakemake/locks: interrupted?)"
fi
echo "Workflow: $state"
progress=$(grep -E '^[0-9]+ of [0-9]+ steps \(' "$log" | tail -n 1)
[ -n "$progress" ] && echo "Progress: $progress"
echo

awk -v listRunning=$listRunning '
# total number of jobs of each rule, from the table "Job stats" at the start of the run
/^Job stats:/ { stats = 1; next }
stats && /^total/ { stats = 0; next }
stats && NF == 2 && $2 ~ /^[0-9]+$/ { total[$1] = $2; order[++nrules] = $1; next }
# start of a job: "rule <name>:" or "localrule <name>:", followed by its properties, among which "jobid: <n>"
/^(local)?(rule|checkpoint) [A-Za-z0-9_]+:$/ { block = "job"; rule = $2; sub(/:$/, "", rule); next }
/^Error in rule [A-Za-z0-9_]+:$/ { block = "error"; rule = $4; sub(/:$/, "", rule); next }
block != "" && /^    jobid: [0-9]+$/ {
    id = $2
    ruleOf[id] = rule
    if (block == "job") state[id] = "running"
    else state[id] = "failed"
    next
}
block != "" && /^    log: / { l = $2; sub(/,$/, "", l); logOf[id] = l; next }
block != "" && /^    wildcards: / { w = $0; sub(/^    wildcards: /, "", w); wildcardsOf[id] = w; next }
block != "" && !/^    / { block = "" }
/^Trying to restart job [0-9]+\.$/ { id = $5; sub(/\.$/, "", id); state[id] = "waiting"; next }
/^Finished jobid: [0-9]+ / { state[$3] = "done"; next }
END {
    for (id in state) count[ruleOf[id], state[id]]++
    printf "%-32s %7s %7s %8s %8s %7s\n", "rule", "total", "done", "running", "waiting", "failed"
    for (i = 1; i <= nrules; i++) {
        r = order[i]
        if (r == "all") continue
        d = count[r, "done"]; ru = count[r, "running"]; f = count[r, "failed"]
        printf "%-32s %7d %7d %8d %8d %7d\n", r, total[r], d, ru, total[r] - d - ru - f, f
        T += total[r]; D += d; R += ru; F += f
    }
    printf "%-32s %7d %7d %8d %8d %7d\n", "total", T, D, R, T - D - R - F, F
    if (F > 0) {
        printf "\nFailed jobs:\n"
        for (id in state) if (state[id] == "failed")
            printf "  %s (jobid %s%s)\n    log: %s\n", ruleOf[id], id, wildcardsOf[id] ? ", " wildcardsOf[id] : "", logOf[id] ? logOf[id] : "-"
    }
    if (listRunning && R > 0) {
        printf "\nRunning jobs:\n"
        for (id in state) if (state[id] == "running")
            printf "  %s (jobid %s%s)\n", ruleOf[id], id, wildcardsOf[id] ? ", " wildcardsOf[id] : ""
    }
}' "$log"

# jobs submitted to HTCondor: summary of condor_q (idle = in the queue, held = blocked)
if grep -q 'profiles/htcondor' "$log" && command -v condor_q > /dev/null; then
    echo
    echo "HTCondor (condor_q -totals):"
    condor_q -totals 2> /dev/null | tail -n 3
fi
