from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.Instance import Instance
from src.Runner import Runner
from typing import Optional
from src.types import Chromosome, GenerationCallback, Rng
from tests.helpers import make_instance

NUM_GENERATIONS = 2

class FakeBrkga:
    """Returns a makespan drawn from the given rng, so it depends only on the seed.

    The history goes from makespan + NUM_GENERATIONS at generation 0 down to the makespan at the last generation.
    """

    def run(self, instance: Instance, rng: Rng, on_generation: Optional[GenerationCallback] = None) -> tuple[Chromosome, int]:
        makespan = int(rng.integers(10, 20))

        if on_generation is not None:
            for num_generation in range(NUM_GENERATIONS + 1):
                on_generation(num_generation, makespan + NUM_GENERATIONS - num_generation)

        return rng.random(1), makespan

def make_instances() -> list[Instance]:
    return [
        make_instance(3)._replace(name="a", best_known_makespan=10, is_proven_optimal=True),
        make_instance(3)._replace(name="b", best_known_makespan=12, is_proven_optimal=False),
    ]

def run(tmp_path: Path, num_runs: int = 3, base_seed: int = 5) -> pd.DataFrame:
    path = tmp_path / "results" / "runs.csv"
    Runner(FakeBrkga(), num_runs=num_runs, base_seed=base_seed).run(make_instances(), path)

    return pd.read_csv(path)

def run_with_history(tmp_path: Path, num_runs: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs_path = tmp_path / "results" / "runs.csv"
    history_path = tmp_path / "results" / "history.csv"
    Runner(FakeBrkga(), num_runs=num_runs, base_seed=0).run(make_instances(), runs_path, history_path)

    return pd.read_csv(runs_path), pd.read_csv(history_path)

def test_run_writes_one_row_per_run_with_expected_columns(tmp_path: Path) -> None:
    runs = run(tmp_path)

    assert list(runs.columns) == Runner.COLUMNS
    assert list(runs["instance"]) == ["a", "a", "a", "b", "b", "b"]
    assert list(runs["run"]) == [1, 2, 3, 1, 2, 3]

def test_run_increments_seed_across_instances(tmp_path: Path) -> None:
    assert list(run(tmp_path)["seed"]) == [5, 6, 7, 8, 9, 10]

def test_run_records_makespan_from_seed(tmp_path: Path) -> None:
    runs = run(tmp_path)
    expected = [FakeBrkga().run(make_instance(3), np.random.default_rng(seed))[1] for seed in runs["seed"]]

    assert list(runs["makespan"]) == expected
    assert (runs["time_seconds"] >= 0).all()

def test_run_records_best_known_solution_of_instance(tmp_path: Path) -> None:
    runs = run(tmp_path)

    assert list(runs["best_known_makespan"]) == [10, 10, 10, 12, 12, 12]
    assert list(runs["is_proven_optimal"]) == [True, True, True, False, False, False]

def test_run_overwrites_existing_file(tmp_path: Path) -> None:
    run(tmp_path, num_runs=3)

    assert len(run(tmp_path, num_runs=1)) == 2

@pytest.mark.parametrize("num_runs", [0, -1])
def test_rejects_non_positive_num_runs(num_runs: int) -> None:
    with pytest.raises(ValueError, match="num_runs"):
        Runner(FakeBrkga(), num_runs=num_runs, base_seed=0)

def test_run_writes_history_of_every_generation_of_every_run(tmp_path: Path) -> None:
    runs, history = run_with_history(tmp_path)

    assert list(history.columns) == Runner.HISTORY_COLUMNS
    assert list(history["instance"]) == ["a"] * 6 + ["b"] * 6
    assert list(history["run"]) == [1, 1, 1, 2, 2, 2] * 2
    assert list(history["num_generation"]) == [0, 1, 2] * 4
    assert list(history["best_known_makespan"]) == [10] * 6 + [12] * 6

def test_run_history_records_elapsed_time_of_each_generation(tmp_path: Path) -> None:
    runs, history = run_with_history(tmp_path)

    for (instance, run), run_history in history.groupby(["instance", "run"]):
        elapsed_seconds = list(run_history["elapsed_seconds"])
        time_seconds = runs[(runs["instance"] == instance) & (runs["run"] == run)]["time_seconds"].iloc[0]

        assert elapsed_seconds[0] >= 0
        assert elapsed_seconds == sorted(elapsed_seconds)
        assert elapsed_seconds[-1] <= time_seconds

def test_run_history_ends_at_makespan_of_each_run(tmp_path: Path) -> None:
    runs, history = run_with_history(tmp_path)
    last_generations = history[history["num_generation"] == NUM_GENERATIONS]

    assert list(last_generations["best_makespan"]) == list(runs["makespan"])
    assert list(history[history["num_generation"] == 0]["best_makespan"]) == list(runs["makespan"] + NUM_GENERATIONS)

def test_run_without_history_path_does_not_write_history(tmp_path: Path) -> None:
    run(tmp_path)

    assert [path.name for path in (tmp_path / "results").iterdir()] == ["runs.csv"]

def test_run_overwrites_existing_history(tmp_path: Path) -> None:
    run_with_history(tmp_path, num_runs=2)

    _, history = run_with_history(tmp_path, num_runs=1)

    assert len(history) == 2 * (NUM_GENERATIONS + 1)
