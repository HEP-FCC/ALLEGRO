# merge.smk
# merge the outputs of the jobs of a point, and check the number of events of the merged file
#
# Produces <outdir>/<sample>/sim/<point>.root and <outdir>/<sample>/reco/<point>.root from the chunks of
# the point. The same rule is used for both steps, with the wildcard {step} = sim or reco.


rule build_max_tree_size:
    # library preloaded by hadd to raise the maximum size of the trees (hadd fails on trees > 100 GB)
    input:
        WORKFLOW_DIR / "scripts" / "maxTreeSize.C",
    output:
        f"{OUTDIR}/.bin/maxTreeSize_C.so",
    log:
        f"{OUTDIR}/.bin/maxTreeSize.log",
    shell:
        "cp {input} {OUTDIR}/.bin/ && cd {OUTDIR}/.bin && root -b -l -q maxTreeSize.C+ &> $(basename {log})"


rule merge:
    input:
        # all the chunks of the point: Snakemake first runs (or waits for) all the jobs producing them,
        # so the merge starts only when the last job of the point has finished
        chunks=lambda wc: chunk_files(wc.step, wc.sample, wc.point),
        lib=rules.build_max_tree_size.output,
    output:
        f"{OUTDIR}/{{sample}}/{{step}}/{{point}}.root",
    log:
        f"{OUTDIR}/{{sample}}/logs/{{step}}/{{point}}_merge.log",
    params:
        nevt=merged_events,
    # hadd of the ROOT 6.40 nightlies crashes at exit (double free in a global destructor) after writing
    # the complete output: its exit code is only reported, and the output is checked instead. If the check
    # fails, the job fails and Snakemake deletes the (incomplete) output, so that it is redone next time.
    shell:
        "LD_PRELOAD=$(realpath {input.lib}) hadd -f {output} {input.chunks} &> {log} "
        "|| echo \"WARNING: hadd exited with code $?, checking the output\" >> {log}; "
        "python {WORKFLOW_DIR}/scripts/check_events.py {output} {params.nevt} >> {log} 2>&1"
