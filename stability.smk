"""
Seed stability workflow, separate from the main benchmark (Snakefile):

    main workflow's preprocessed data -> one clustering run per seed -> stability tables per dataset

Reruns the stochastic algorithms (kmeans, leiden, spectral) with several seeds on the representations
set in config/stability.yaml, and collects the reruns of each dataset into two tables, laid out like
results.tsv and labels.tsv plus a seed column:
- outputs/stability_results.tsv: one row per seed rerun, with its metrics;
- outputs/stability_labels.tsv: one row per cell and seed rerun, with its predicted cluster.
Only per-seed values are stored; summaries across seeds (mean ± SD, agreement between seeds...)
are computed from these tables when analysing and plotting the results.
The per-seed files live under outputs/stability/, so the main workflow's outputs are untouched.

It reads the preprocessed data the main workflow made,
so run the main workflow first:

    snakemake --cores 4                                   # main benchmark
    snakemake -s stability.smk --cores 4                  # seed stability
    snakemake -s stability.smk -n                         # dry run
"""
from src import paths
from src.clustering.registry import STOCHASTIC_ALGORITHMS


configfile: "config/stability.yaml"


DATASETS = config["datasets"]
NORM_METHODS = config["norm_methods"]
PCA_OPTIONS = config["pca_options"]

# Fixed by design rather than configured:
# - the stochastic algorithms only, as listed in the clustering registry: the deterministic ones
#   give the same clusters with every seed, and a new stochastic algorithm is picked up automatically;
# - every algorithm runs with its default parameters, so they are compared on the same footing
#   (tuned params were tuned with one seed, which would favour the tuned algorithm);
# - 10 seeds, leaving out the main benchmark's seed (42).
ALGORITHMS = list(STOCHASTIC_ALGORITHMS)
SEEDS = list(range(10))

for pca in PCA_OPTIONS:
    if pca not in ("pca", "no_pca"):
        raise ValueError(f"Unknown pca option '{pca}' in config/stability.yaml")

SCRIPTS = f"{workflow.basedir}/scripts"


wildcard_constraints:
    accession="|".join(DATASETS),
    norm_method="|".join(NORM_METHODS),
    pca="pca|no_pca",
    algorithm="|".join(ALGORITHMS),
    seed=r"\d+",


# Every seed rerun of a dataset, in a fixed order, so that each rerun's files and seed are passed
# to the aggregation in the same order.
SEED_RUNS = [
    {"norm_method": norm_method, "pca": pca, "algorithm": algorithm, "seed": seed}
    for norm_method in NORM_METHODS
    for pca in PCA_OPTIONS
    for algorithm in ALGORITHMS
    for seed in SEEDS
]


def seed_run_paths(template):
    return lambda wildcards: [template.format(accession=wildcards.accession, **run) for run in SEED_RUNS]


rule stability_all:
    input:
        expand(paths.STABILITY_RESULTS, accession=DATASETS),
        expand(paths.STABILITY_LABELS_TABLE, accession=DATASETS),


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
