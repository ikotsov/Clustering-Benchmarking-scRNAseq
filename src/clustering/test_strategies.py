import inspect

import numpy as np
import pandas as pd
import pytest

from src.clustering.registry import (
    ALGORITHMS_REQUIRING_N_CLUSTERS,
    AVAILABLE_ALGORITHMS,
    STOCHASTIC_ALGORITHMS,
    ClusteringAlgorithm,
    get_clustering_strategy,
)

DETERMINISTIC_ALGORITHMS = tuple(a for a in AVAILABLE_ALGORITHMS if a not in STOCHASTIC_ALGORITHMS)


def _blobs(n_per_cluster: int = 20, n_clusters: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    cells = pd.Index([f"cell_{i}" for i in range(n_per_cluster * n_clusters)])
    centers = np.repeat(np.arange(n_clusters), n_per_cluster)[:, None] * 10
    return pd.DataFrame(rng.normal(size=(len(cells), 5)) + centers, index=cells)


def _cluster(algorithm: ClusteringAlgorithm, data: pd.DataFrame, **kwargs) -> pd.Series:
    if algorithm in ALGORITHMS_REQUIRING_N_CLUSTERS:
        kwargs["n_clusters"] = 3
    return get_clustering_strategy(algorithm)(data, **kwargs)


@pytest.mark.parametrize("algorithm", AVAILABLE_ALGORITHMS)
def test_only_stochastic_algorithms_take_a_seed(algorithm):
    # Guards the registry list: a stochastic strategy left out of it would always run with the default seed
    takes_seed = "seed" in inspect.signature(get_clustering_strategy(algorithm)).parameters

    assert takes_seed == (algorithm in STOCHASTIC_ALGORITHMS)


@pytest.mark.parametrize("algorithm", DETERMINISTIC_ALGORITHMS)
def test_deterministic_algorithm_is_reproducible(algorithm):
    data = _blobs()

    first = _cluster(algorithm, data)
    second = _cluster(algorithm, data)

    pd.testing.assert_series_equal(first, second)


@pytest.mark.parametrize("algorithm", STOCHASTIC_ALGORITHMS)
def test_stochastic_algorithm_is_reproducible_with_the_same_seed(algorithm):
    data = _blobs()

    first = _cluster(algorithm, data, seed=7)
    second = _cluster(algorithm, data, seed=7)

    pd.testing.assert_series_equal(first, second)
