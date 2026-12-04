"""Parameter tuning of the tuned algorithms, once per normalization + PCA option + objective metric."""
from src.tuning.objectives import get_tuning_objective


rule tune:
    input:
        data=paths.PROCESSED_DATA,
        config=paths.DATASET_CONFIG,
        # Internal tuning never sees the ground truth labels
        labels=lambda wildcards: (
            paths.GROUND_TRUTH_LABELS if get_tuning_objective(TUNED_PARAMS[wildcards.params]) == "external" else []
        ),
    output:
        paths.TUNING_RESULT,
    params:
        n_trials=config["tuning"]["n_trials"],
        objective_metric=lambda wildcards: TUNED_PARAMS[wildcards.params],
        pca_flag=lambda wildcards: "--pca" if wildcards.pca == "pca" else "--no-pca",
        labels_arg=lambda wildcards, input: f"--labels {input.labels}" if input.labels else "",
    log:
        "logs/tune/{accession}/{norm_method}/{pca}/{params}/{algorithm}.log",
    benchmark:
        "benchmarks/tune/{accession}/{norm_method}/{pca}/{params}/{algorithm}.tsv",
    shell:
        "python {SCRIPTS}/tune.py --data {input.data} --config {input.config} {params.labels_arg}"
        " --algorithm {wildcards.algorithm} --norm-method {wildcards.norm_method} {params.pca_flag}"
        " --n-trials {params.n_trials}"
        " --objective-metric {params.objective_metric}"
        " --out {output} 2> {log}"


rule aggregate_tuning:
    input:
        expand(
            paths.TUNING_RESULT, params=list(TUNED_PARAMS), norm_method=NORM_METHODS, pca=PCA_OPTIONS,
            algorithm=TUNED_ALGORITHMS, allow_missing=True,
        ),
    output:
        paths.CLUSTERING_PARAMS,
    log:
        "logs/aggregate_tuning/{accession}.log",
    benchmark:
        "benchmarks/aggregate_tuning/{accession}.tsv",
    shell:
        "python {SCRIPTS}/aggregate_tuning.py --out {output} {input} 2> {log}"
