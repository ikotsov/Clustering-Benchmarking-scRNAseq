"""
Benchmark runs: cluster and score every run, build its permutation null, and collect all runs of a dataset
into results.tsv and labels.tsv.
"""


def benchmark_inputs(wildcards):
    inputs = {
        "data": paths.PROCESSED_DATA.format(**dict(wildcards.items())),
        "config": paths.DATASET_CONFIG.format(accession=wildcards.accession),
        "labels": paths.GROUND_TRUTH_LABELS.format(accession=wildcards.accession),
    }
    if wildcards.params == "default":
        return inputs
    if wildcards.algorithm not in TUNED_ALGORITHMS:
        raise ValueError(f"'{wildcards.algorithm}' is not tuned, so it has no tuned run")
    # Tuning and run paths share the {params} label, so a tuned run reads the tuning result of its own label
    inputs["params"] = paths.TUNING_RESULT.format(**dict(wildcards.items()))
    return inputs


def expand_runs(template):
    return expand(
        template, params="default", algorithm=ALGORITHMS,
        norm_method=NORM_METHODS, pca=PCA_OPTIONS, allow_missing=True,
    ) + expand(
        template, params=list(TUNED_PARAMS), algorithm=TUNED_ALGORITHMS,
        norm_method=NORM_METHODS, pca=PCA_OPTIONS, allow_missing=True,
    )


rule benchmark:
    input:
        unpack(benchmark_inputs),
    output:
        result=paths.RUN_RESULT,
        labels=paths.RUN_LABELS,
    params:
        pca_flag=lambda wildcards: "--pca" if wildcards.pca == "pca" else "--no-pca",
        params_arg=lambda wildcards, input: (
            f"--params {input.params} --tuning-metric {TUNED_PARAMS[wildcards.params]}"
            if "params" in input.keys() else ""
        ),
    log:
        "logs/benchmark/{accession}/{norm_method}/{pca}/{params}/{algorithm}.log",
    benchmark:
        "benchmarks/benchmark/{accession}/{norm_method}/{pca}/{params}/{algorithm}.tsv",
    shell:
        "python {SCRIPTS}/benchmark.py --dataset {wildcards.accession} --algorithm {wildcards.algorithm}"
        " --norm-method {wildcards.norm_method} {params.pca_flag}"
        " --data {input.data} --config {input.config} --labels {input.labels} {params.params_arg}"
        " --out {output.result} --out-labels {output.labels} 2> {log}"


rule permutation_test:
    input:
        data=paths.PROCESSED_DATA,
        run_labels=paths.RUN_LABELS,
        labels=paths.GROUND_TRUTH_LABELS,
    output:
        paths.RUN_NULL,
    params:
        n_permutations=config["permutation_test"]["n_permutations"],
    log:
        "logs/permutation_test/{accession}/{norm_method}/{pca}/{params}/{algorithm}.log",
    benchmark:
        "benchmarks/permutation_test/{accession}/{norm_method}/{pca}/{params}/{algorithm}.tsv",
    shell:
        "python {SCRIPTS}/permutation_test.py --data {input.data} --run-labels {input.run_labels}"
        " --labels {input.labels} --n-permutations {params.n_permutations}"
        " --out {output} 2> {log}"


rule aggregate_runs:
    input:
        runs=expand_runs(paths.RUN_RESULT),
        nulls=expand_runs(paths.RUN_NULL),
        biologicals=expand_runs(paths.RUN_BIOLOGICAL),
        labels=expand_runs(paths.RUN_LABELS),
    output:
        results=paths.RESULTS,
        labels=paths.RUN_LABELS_TABLE,
    log:
        "logs/aggregate_runs/{accession}.log",
    benchmark:
        "benchmarks/aggregate_runs/{accession}.tsv",
    shell:
        "python {SCRIPTS}/aggregate_runs.py --dataset {wildcards.accession}"
        " --out {output.results} --out-labels {output.labels} {input.runs}"
        " --null-results {input.nulls} --biological-results {input.biologicals}"
        " --run-labels {input.labels} 2> {log}"
