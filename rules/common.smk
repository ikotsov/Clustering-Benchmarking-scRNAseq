"""
Settings and helpers shared by the rule files: the run settings read from config/config.yaml,
the wildcard constraints, and the targets of the default rule.
"""
import yaml

from typing import get_args

from src import paths
from src.clustering.registry import STOCHASTIC_ALGORITHMS
from src.dataset_config import load_dataset_config, parse_species
from src.tuning.objectives import get_params_label
from src.tuning.types import ObjectiveMetric


with open("config/datasets.yaml") as f:
    SOURCES = yaml.safe_load(f)

DATASETS = config["datasets"]
NORM_METHODS = config["norm_methods"]
ALGORITHMS = config["algorithms"]
TUNED_ALGORITHMS = config["tuning"]["algorithms"]
for metric in config["tuning"]["objective_metrics"]:
    if metric not in get_args(ObjectiveMetric):
        raise ValueError(f"Unknown tuning objective metric '{metric}' in config/config.yaml")
# The {params} label of each tuning, e.g. "tuned_silhouette", mapped to its metric
TUNED_PARAMS = {get_params_label(metric): metric for metric in config["tuning"]["objective_metrics"]}
PCA_OPTIONS = ["pca", "no_pca"]

SCRIPTS = f"{workflow.basedir}/scripts"


# Seed stability: reruns of the stochastic algorithms with several seeds.
STABILITY = config["stability"]
STABILITY_DATASETS = STABILITY["datasets"]
STABILITY_NORM_METHODS = STABILITY["norm_methods"]
STABILITY_PCA_OPTIONS = STABILITY["pca_options"]
for pca in STABILITY_PCA_OPTIONS:
    if pca not in PCA_OPTIONS:
        raise ValueError(f"Unknown stability pca option '{pca}' in config/config.yaml")
# Fixed by design rather than configured:
# - the stochastic algorithms only, as listed in the clustering registry: the deterministic ones
#   give the same clusters with every seed, and a new stochastic algorithm is picked up automatically;
# - every algorithm runs with its default parameters, so they are compared on the same footing
#   (tuned params were tuned with one seed, which would favour the tuned algorithm);
# - 10 seeds, leaving out the main benchmark's seed (42).
STABILITY_ALGORITHMS = list(STOCHASTIC_ALGORITHMS)
STABILITY_SEEDS = list(range(10))


def _union(*lists):
    return list(dict.fromkeys(item for values in lists for item in values))


# Wildcards match any text by default, slashes included. pca in particular must stay constrained:
# otherwise processed/{norm_method}/umap.csv.gz would also match processed/{norm_method}/{pca}.csv.gz.
# The stability settings may name datasets, normalizations and algorithms the main benchmark leaves out.
wildcard_constraints:
    accession="|".join(_union(DATASETS, STABILITY_DATASETS)),
    norm_method="|".join(_union(NORM_METHODS, STABILITY_NORM_METHODS)),
    pca="pca|no_pca",
    params="|".join(["default", *TUNED_PARAMS]),
    algorithm="|".join(_union(ALGORITHMS, STABILITY_ALGORITHMS)),
    seed=r"\d+",


def dataset_species(wildcards):
    return parse_species(load_dataset_config(paths.DATASET_CONFIG.format(accession=wildcards.accession)))


def dataset_annotation(wildcards):
    return paths.GENE_ANNOTATION.format(species=dataset_species(wildcards))


def stability_targets():
    return (
        expand(paths.STABILITY_RESULTS, accession=STABILITY_DATASETS)
        + expand(paths.STABILITY_LABELS_TABLE, accession=STABILITY_DATASETS)
    )


def get_final_output():
    """Targets of the default rule: the benchmark of every dataset, plus the seed stability runs when activated."""
    targets = [
        *expand(paths.RESULTS, accession=DATASETS),
        *expand(paths.RUN_LABELS_TABLE, accession=DATASETS),
        *expand(paths.UMAP, accession=DATASETS, norm_method=NORM_METHODS),
    ]
    if TUNED_ALGORITHMS:
        targets += expand(paths.CLUSTERING_PARAMS, accession=DATASETS)
    if STABILITY["activate"]:
        targets += stability_targets()
    return targets
