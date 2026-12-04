"""
Biological evaluation: whether the marker genes of each run's clusters match reference gene sets
(DE markers of the ground-truth cell types, plus any marker databases) more than random gene sets do.
"""
from src.dataset_config import parse_marker_databases


def dataset_marker_index(wildcards):
    # Only datasets whose config sets marker databases need the gene marker index
    config_path = paths.DATASET_CONFIG.format(accession=wildcards.accession)
    return paths.GENE_MARKER_INDEX if parse_marker_databases(load_dataset_config(config_path)) else []


rule gene_marker_index:
    input:
        paths.GENE_MARKER_SOURCES,
    output:
        paths.GENE_MARKER_INDEX,
    log:
        "logs/gene_marker_index.log",
    shell:
        "python {SCRIPTS}/generate_gene_marker_index.py 2> {log}"


rule reference_sets:
    input:
        raw=paths.RAW_COUNTS,
        config=paths.DATASET_CONFIG,
        annotation=dataset_annotation,
        labels=paths.GROUND_TRUTH_LABELS,
        marker_index=dataset_marker_index,
    output:
        paths.REFERENCE_SETS,
    params:
        marker_index_arg=lambda wildcards, input: f"--marker-index {input.marker_index}" if input.marker_index else "",
    log:
        "logs/reference_sets/{accession}.log",
    benchmark:
        "benchmarks/reference_sets/{accession}.tsv",
    shell:
        "python {SCRIPTS}/reference_sets.py --raw {input.raw} --config {input.config}"
        " --annotation {input.annotation} --labels {input.labels} {params.marker_index_arg}"
        " --out {output} 2> {log}"


rule biological_evaluation:
    input:
        raw=paths.RAW_COUNTS,
        config=paths.DATASET_CONFIG,
        annotation=dataset_annotation,
        run_labels=paths.RUN_LABELS,
        reference_sets=paths.REFERENCE_SETS,
    output:
        paths.RUN_BIOLOGICAL,
    params:
        n_samples=config["biological_evaluation"]["n_samples"],
        min_marker_genes=config["biological_evaluation"]["min_marker_genes"],
    log:
        "logs/biological_evaluation/{accession}/{norm_method}/{pca}/{params}/{algorithm}.log",
    benchmark:
        "benchmarks/biological_evaluation/{accession}/{norm_method}/{pca}/{params}/{algorithm}.tsv",
    shell:
        "python {SCRIPTS}/biological_evaluation.py --raw {input.raw} --config {input.config}"
        " --annotation {input.annotation} --run-labels {input.run_labels}"
        " --reference-sets {input.reference_sets} --n-samples {params.n_samples}"
        " --min-marker-genes {params.min_marker_genes} --out {output} 2> {log}"
