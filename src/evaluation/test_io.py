import pandas as pd
import pytest

from .biological.io import save_biological_evaluation
from .biological.types import BiologicalEvaluation
from .io import aggregate_run_results, aggregate_stability, save_run_result


def _save_run(path, algorithm):
    save_run_result(
        algorithm=algorithm, preprocessing="log_cpm", with_pca=True, tuning_metric=None,
        metrics={"ari": 0.5}, output_path=path, n_cells=10, n_features=2,
        clustering_resources={"wall_time_s": 1.0},
    )


def test_aggregate_run_results_adds_the_biological_summary_of_each_run(tmp_path):
    runs, biologicals = [], []
    for algorithm, jaccard in [("kmeans", 0.4), ("leiden", 0.9)]:
        runs.append(tmp_path / f"{algorithm}.json")
        biologicals.append(tmp_path / f"{algorithm}_biological.json")
        _save_run(runs[-1], algorithm)
        save_biological_evaluation(
            biologicals[-1],
            BiologicalEvaluation(
                records=pd.DataFrame({"cluster_id": ["0"], "p_value": [float("nan")]}),
                cluster_markers={"0": ["g1"]},
                summary={"bio_de_markers_jaccard": jaccard, "bio_n_clusters": 3},
            ),
            n_samples=100, seed=3,
        )

    aggregate_run_results("D", runs, tmp_path / "results.tsv", biological_result_paths=biologicals)

    table = pd.read_csv(tmp_path / "results.tsv", sep="\t").set_index("algorithm")
    assert table.loc["kmeans", "bio_de_markers_jaccard"] == pytest.approx(0.4)
    assert table.loc["leiden", "bio_de_markers_jaccard"] == pytest.approx(0.9)
    assert table.loc["leiden", "bio_n_clusters"] == 3


def test_aggregate_run_results_needs_one_biological_result_per_run(tmp_path):
    _save_run(tmp_path / "kmeans.json", "kmeans")

    with pytest.raises(ValueError, match="biological"):
        aggregate_run_results("D", [tmp_path / "kmeans.json"], tmp_path / "results.tsv", biological_result_paths=[])


CELLS = ["c0", "c1", "c2", "c3"]


def _save_seed_run(tmp_path, algorithm, seed, ari, clusters):
    result = tmp_path / f"{algorithm}_seed_{seed}.json"
    labels = tmp_path / f"{algorithm}_seed_{seed}_labels.csv"
    save_run_result(
        algorithm=algorithm, preprocessing="log_cpm", with_pca=True, tuning_metric=None,
        metrics={"ari": ari, "silhouette": None}, output_path=result, n_cells=len(CELLS), n_features=2,
        clustering_resources={"wall_time_s": 1.0},
    )
    pd.Series(clusters, index=pd.Index(CELLS, name="cell_id"), name="cluster").to_csv(labels)
    return result, labels


def test_aggregate_stability_keeps_one_row_per_seed_run(tmp_path):
    runs = [
        _save_seed_run(tmp_path, "kmeans", 3, 0.6, [0, 0, 1, 1]),
        _save_seed_run(tmp_path, "kmeans", 7, 0.8, [1, 1, 0, 0]),
        _save_seed_run(tmp_path, "leiden", 3, 0.9, [0, 1, 2, 2]),
    ]
    results, labels = zip(*runs)

    aggregate_stability("D", results, labels, [3, 7, 3], tmp_path / "results.tsv", tmp_path / "labels.tsv")

    table = pd.read_csv(tmp_path / "results.tsv", sep="\t")
    assert list(table["algorithm"]) == ["kmeans", "kmeans", "leiden"]
    assert list(table["seed"]) == [3, 7, 3]
    assert list(table["ari"]) == pytest.approx([0.6, 0.8, 0.9])
    assert set(table["dataset"]) == {"D"} and set(table["params"]) == {"default"} and set(table["pca"]) == {"pca"}
    assert table["silhouette"].isna().all()  # undefined metrics stay empty, not 0
    assert list(table["clustering_wall_time_s"]) == pytest.approx([1.0, 1.0, 1.0])
    assert not any(column.endswith(("_mean", "_sd")) for column in table.columns)  # no summaries

    cells = pd.read_csv(tmp_path / "labels.tsv", sep="\t")
    assert len(cells) == 3 * len(CELLS)
    kmeans_seed_7 = cells[(cells["algorithm"] == "kmeans") & (cells["seed"] == 7)]
    assert list(kmeans_seed_7["cell_id"]) == CELLS
    assert list(kmeans_seed_7["cluster"]) == [1, 1, 0, 0]


@pytest.mark.parametrize("n_labels, n_seeds, what", [(0, 1, "label files"), (1, 0, "seeds")])
def test_aggregate_stability_needs_one_label_file_and_seed_per_run(tmp_path, n_labels, n_seeds, what):
    result, labels = _save_seed_run(tmp_path, "kmeans", 0, 0.5, [0, 0, 1, 1])
    with pytest.raises(ValueError, match=f"{what} for 1 runs"):
        aggregate_stability("D", [result], [labels] * n_labels, [0] * n_seeds,
                            tmp_path / "results.tsv", tmp_path / "labels.tsv")
