"""
Collect the seed reruns of one dataset into its stability results table (one row per rerun, with its seed
and metrics) and its stability labels table (one row per cell and rerun, with its predicted cluster), e.g.:

    python scripts/aggregate_stability.py \\
        --dataset GSE118767_10x_5cl \\
        --out data/datasets/GSE118767_10x_5cl/outputs/stability_results.tsv \\
        --out-labels data/datasets/GSE118767_10x_5cl/outputs/stability_labels.tsv \\
        data/datasets/GSE118767_10x_5cl/outputs/stability/log_cpm/pca/kmeans/seed_0.json \\
        data/datasets/GSE118767_10x_5cl/outputs/stability/log_cpm/pca/kmeans/seed_1.json \\
        --run-labels data/datasets/GSE118767_10x_5cl/outputs/stability/log_cpm/pca/kmeans/seed_0_labels.csv \\
                     data/datasets/GSE118767_10x_5cl/outputs/stability/log_cpm/pca/kmeans/seed_1_labels.csv \\
        --seeds 0 1
"""
import argparse
from pathlib import Path

from src.evaluation import aggregate_stability
from src.logging_config import configure_logging


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True,
                        help="Dataset accession ID (recorded in the results table)")
    parser.add_argument("--out", type=Path, required=True,
                        help="Where to save the stability results table (TSV)")
    parser.add_argument("--out-labels", type=Path, required=True,
                        help="Where to save the stability labels table (TSV)")
    parser.add_argument("run_results", type=Path, nargs="+",
                        help="Result file (JSON) of each seed rerun")
    parser.add_argument("--run-labels", type=Path, nargs="+", required=True,
                        help="Predicted labels (CSV) of each seed rerun, in the order of the run results")
    parser.add_argument("--seeds", type=int, nargs="+", required=True,
                        help="Seed of each rerun, in the order of the run results")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_logging()
    aggregate_stability(
        dataset=args.dataset,
        run_result_paths=args.run_results,
        run_labels_paths=args.run_labels,
        seeds=args.seeds,
        results_path=args.out,
        labels_path=args.out_labels,
    )


if __name__ == "__main__":
    main()
