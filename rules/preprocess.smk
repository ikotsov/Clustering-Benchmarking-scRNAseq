"""Data preparation: raw sources -> counts and labels -> normalized (+ PCA) data, and the 2D UMAP for plots."""
import shlex


def source_args(wildcards):
    # Each source name becomes an argument of the dataset's prepare script (series_matrix -> --series-matrix).
    return " ".join(
        f"--{name.replace('_', '-')} {shlex.quote(path)}"
        for name, path in SOURCES[wildcards.accession].items()
    )


rule prepare:
    input:
        lambda wildcards: list(SOURCES[wildcards.accession].values()),
    output:
        counts=paths.RAW_COUNTS,
        labels=paths.GROUND_TRUTH_LABELS,
    params:
        sources=source_args,
    log:
        "logs/prepare/{accession}.log",
    benchmark:
        "benchmarks/prepare/{accession}.tsv",
    shell:
        "python {SCRIPTS}/prepare/{wildcards.accession}.py {params.sources}"
        " --out-counts {output.counts} --out-labels {output.labels} 2> {log}"


rule preprocess:
    input:
        raw=paths.RAW_COUNTS,
        config=paths.DATASET_CONFIG,
        annotation=dataset_annotation,
    output:
        pca=expand(paths.PROCESSED_DATA, pca="pca", allow_missing=True),
        no_pca=expand(paths.PROCESSED_DATA, pca="no_pca", allow_missing=True),
        hvgs=paths.HVGS,
    params:
        pca_variance_ratio=config["pca_variance_ratio"],
    log:
        "logs/preprocess/{accession}/{norm_method}.log",
    benchmark:
        "benchmarks/preprocess/{accession}/{norm_method}.tsv",
    shell:
        "python {SCRIPTS}/preprocess.py --raw {input.raw} --config {input.config}"
        " --annotation {input.annotation} --norm-method {wildcards.norm_method}"
        " --pca-variance-ratio {params.pca_variance_ratio}"
        " --out-pca {output.pca} --out-no-pca {output.no_pca} --out-hvgs {output.hvgs} 2> {log}"


rule embed:
    input:
        expand(paths.PROCESSED_DATA, pca="pca", allow_missing=True),
    output:
        paths.UMAP,
    log:
        "logs/embed/{accession}/{norm_method}.log",
    benchmark:
        "benchmarks/embed/{accession}/{norm_method}.tsv",
    shell:
        "python {SCRIPTS}/embed.py --data {input} --out {output} 2> {log}"
