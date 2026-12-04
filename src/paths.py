"""
Path conventions for the files the workflow reads and writes.

Templates are relative to the project root and use `{wildcard}` placeholders, so the Snakefile
can use them directly as rule patterns, while scripts and notebooks fill them in with `resolve`.
"""
from pathlib import Path

from src.constants import PROJECT_ROOT


DATASET_DIR = "data/datasets/{accession}"
DATASET_CONFIG = DATASET_DIR + "/config.yaml"
RAW_COUNTS = DATASET_DIR + "/interim/counts.csv.gz"
GROUND_TRUTH_LABELS = DATASET_DIR + "/interim/ground_truth_labels.csv"
PROCESSED_DATA = DATASET_DIR + "/processed/{norm_method}/{pca}.csv.gz"
HVGS = DATASET_DIR + "/processed/{norm_method}/hvgs.tsv"
UMAP = DATASET_DIR + "/processed/{norm_method}/umap.csv.gz"
TUNING_RESULT = DATASET_DIR + \
    "/outputs/tuning/{norm_method}/{pca}/{params}/{algorithm}.json"
RUN_RESULT = DATASET_DIR + \
    "/outputs/runs/{norm_method}/{pca}/{params}/{algorithm}.json"
RUN_LABELS = DATASET_DIR + \
    "/outputs/runs/{norm_method}/{pca}/{params}/{algorithm}_labels.csv"
RUN_NULL = DATASET_DIR + \
    "/outputs/runs/{norm_method}/{pca}/{params}/{algorithm}_null.npz"
RUN_BIOLOGICAL = DATASET_DIR + \
    "/outputs/runs/{norm_method}/{pca}/{params}/{algorithm}_biological.json"
REFERENCE_SETS = DATASET_DIR + "/outputs/reference_sets.json"
STABILITY_RUN_RESULT = DATASET_DIR + \
    "/outputs/stability/{norm_method}/{pca}/{algorithm}/seed_{seed}.json"
STABILITY_RUN_LABELS = DATASET_DIR + \
    "/outputs/stability/{norm_method}/{pca}/{algorithm}/seed_{seed}_labels.csv"
STABILITY_RESULTS = DATASET_DIR + "/outputs/stability_results.tsv"
STABILITY_LABELS_TABLE = DATASET_DIR + "/outputs/stability_labels.tsv"
CLUSTERING_PARAMS = DATASET_DIR + "/outputs/clustering_params.json"
RESULTS = DATASET_DIR + "/outputs/results.tsv"
RUN_LABELS_TABLE = DATASET_DIR + "/outputs/labels.tsv"

GENE_ANNOTATION = "data/annotations/gene_annotation_{species}.csv"
GENE_MARKER_SOURCES = [
    "data/gene_markers/Cell_marker_Human.xlsx",
    "data/gene_markers/Cell_marker_Mouse.xlsx",
    "data/gene_markers/ScTypeDB_full.xlsx",
]
GENE_MARKER_INDEX = "data/gene_markers/outputs/gene_marker_index.json"


def resolve(template: str, **wildcards: object) -> Path:
    """
    Fills in a path template and anchors it at the project root, e.g.
    resolve(PROCESSED_DATA, accession="E-MTAB-3321", norm_method="log_cpm", pca="pca")
    -> <project root>/data/datasets/E-MTAB-3321/processed/log_cpm/pca.csv.gz
    """
    return PROJECT_ROOT / template.format(**wildcards)


def get_pca_label(with_pca: bool) -> str:
    return "pca" if with_pca else "no_pca"


def processed_data_path(accession: str, norm_method: str, with_pca: bool) -> Path:
    return resolve(PROCESSED_DATA, accession=accession, norm_method=norm_method, pca=get_pca_label(with_pca))
