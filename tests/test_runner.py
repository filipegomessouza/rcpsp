from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.Instance import Instance
from src.Runner import Runner
from src.types import Chromosome, Rng
from tests.helpers import make_instance

class FakeBrkga:
    """Returns a makespan drawn from the given rng, so it depends only on the seed."""

    def run(self, instance: Instance, rng: Rng) -> tuple[Chromosome, int]:
        return rng.random(1), int(rng.integers(10, 20))

def make_instances() -> list[Instance]:
    return [
        make_instance(3)._replace(name="a", best_known_makespan=10, is_proven_optimal=True),
        make_instance(3)._replace(name="b", best_known_makespan=12, is_proven_optimal=False),
    ]

def run(tmp_path: Path, num_runs: int = 3, base_seed: int = 5) -> pd.DataFrame:
    path = tmp_path / "results" / "runs.csv"
    Runner(FakeBrkga(), num_runs=num_runs, base_seed=base_seed).run(make_instances(), path)

    return pd.read_csv(path)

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
