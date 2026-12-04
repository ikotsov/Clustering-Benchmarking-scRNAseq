"""
Clustering benchmark workflow:

    prepare -> preprocess -> tune -> aggregate_tuning
                          \\-> benchmark -> permutation_test ------> aggregate_runs
                                        \\-> biological_evaluation -/
                          \\-> embed (2D UMAP for plots only)
                          \\-> stability_run (one per seed) -> aggregate_stability   (only when activated)
    prepare -> reference_sets -> biological_evaluation
    gene_marker_index -> reference_sets (only for datasets whose config sets marker databases)

Every algorithm is benchmarked with its default parameters; the tuned algorithms are benchmarked
again with the parameters tuned on the same normalization + PCA representation, once per tuning
objective metric: external ones score against the ground truth labels, internal ones the clusters alone,
as without labels. Tuning and run outputs are both labelled "tuned_<metric>" (see src.tuning.objectives.get_params_label).
permutation_test scores shuffles of each run's predicted labels, so that results.tsv can compare
every run with random labels of the same cluster sizes (null means and empirical p-values).
biological_evaluation tests whether the marker genes of each run's clusters match the reference sets
(DE markers of the ground-truth cell types, plus any marker databases) more than expression-matched random
gene sets do; results.tsv gets its summary (bio_* columns).
The seed stability part reruns the stochastic algorithms with several seeds and collects every rerun
into stability_results.tsv and stability_labels.tsv; it is switched on and off in the config.

The rules live in rules/, one file per stage; rules/common.smk holds the settings and helpers they share.
Run settings live in config/config.yaml, each dataset's source files in config/datasets.yaml,
and each dataset's analysis parameters in data/datasets/<accession>/config.yaml.

    snakemake --cores 4                  # run everything that is missing or out of date
    snakemake -n                         # dry run: list the jobs without running them
    snakemake stability_all --cores 4    # only the seed stability part, even when not activated
"""


configfile: "config/config.yaml"


include: "rules/common.smk"


rule all:
    default_target: True
    input:
        get_final_output(),


include: "rules/preprocess.smk"
include: "rules/tuning.smk"
include: "rules/benchmark.smk"
include: "rules/biological.smk"
include: "rules/stability.smk"
