"""
Seed stability: rerun the stochastic algorithms with several seeds, with their default parameters,
on the representations set in the stability section of config/config.yaml, and collect the reruns of each
dataset into two tables laid out like results.tsv and labels.tsv plus a seed column:
- outputs/stability_results.tsv: one row per seed rerun, with its metrics;
- outputs/stability_labels.tsv: one row per cell and seed rerun, with its predicted cluster.
Only per-seed values are stored; summaries across seeds (mean ± SD, agreement between seeds...)
are computed from these tables when analysing and plotting the results.
The per-seed files live under outputs/stability/, apart from the benchmark's runs.
"""


# Every seed rerun of a dataset, in a fixed order, so that each rerun's files and seed are passed
# to the aggregation in the same order.
SEED_RUNS = [
    {"norm_method": norm_method, "pca": pca, "algorithm": algorithm, "seed": seed}
    for norm_method in STABILITY_NORM_METHODS
    for pca in STABILITY_PCA_OPTIONS
    for algorithm in STABILITY_ALGORITHMS
    for seed in STABILITY_SEEDS
]


def seed_run_paths(template):
    return lambda wildcards: [template.format(accession=wildcards.accession, **run) for run in SEED_RUNS]


# Runs only the seed stability part (and whatever it needs), whether or not it is activated in the config:
#     snakemake stability_all --cores 4
rule stability_all:
    input:
        stability_targets(),


rule stability_run:
    input:
        data=paths.PROCESSED_DATA,
        config=paths.DATASET_CONFIG,
        labels=paths.GROUND_TRUTH_LABELS,
    output:
        result=paths.STABILITY_RUN_RESULT,
        labels=paths.STABILITY_RUN_LABELS,
    params:
        pca_flag=lambda wildcards: "--pca" if wildcards.pca == "pca" else "--no-pca",
    log:
        "logs/stability/{accession}/{norm_method}/{pca}/{algorithm}/seed_{seed}.log",
    benchmark:
        "benchmarks/stability/{accession}/{norm_method}/{pca}/{algorithm}/seed_{seed}.tsv",
    shell:
        "python {SCRIPTS}/benchmark.py --dataset {wildcards.accession} --algorithm {wildcards.algorithm}"
        " --norm-method {wildcards.norm_method} {params.pca_flag}"
        " --data {input.data} --config {input.config} --labels {input.labels}"
        " --seed {wildcards.seed}"
        " --out {output.result} --out-labels {output.labels} 2> {log}"


rule aggregate_stability:
    input:
        runs=seed_run_paths(paths.STABILITY_RUN_RESULT),
        labels=seed_run_paths(paths.STABILITY_RUN_LABELS),
    output:
        results=paths.STABILITY_RESULTS,
        labels=paths.STABILITY_LABELS_TABLE,
    params:
        seeds=" ".join(str(run["seed"]) for run in SEED_RUNS),
    log:
        "logs/aggregate_stability/{accession}.log",
    benchmark:
        "benchmarks/aggregate_stability/{accession}.tsv",
    shell:
        "python {SCRIPTS}/aggregate_stability.py --dataset {wildcards.accession}"
        " --out {output.results} --out-labels {output.labels}"
        " {input.runs} --run-labels {input.labels} --seeds {params.seeds} 2> {log}"
