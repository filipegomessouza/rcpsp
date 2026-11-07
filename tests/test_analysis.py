from pathlib import Path
import pandas as pd
import pytest
from src.Analysis import Analysis

RUNS = """\
instance,run,seed,makespan,time_seconds,best_known_makespan,is_proven_optimal
j302_1,1,0,44,2.0,40,True
j302_1,2,1,48,1.0,40,True
j301_1,1,2,50,3.0,50,False
j301_1,2,3,50,5.0,50,False
"""

@pytest.fixture
def summary(tmp_path: Path) -> pd.DataFrame:
    path = tmp_path / "runs.csv"
    path.write_text(RUNS)

    return Analysis().read(path)

def test_read_returns_one_row_per_instance_in_file_order(summary: pd.DataFrame) -> None:
    assert list(summary["instance"]) == ["j302_1", "j301_1"]

def test_read_returns_expected_columns(summary: pd.DataFrame) -> None:
    assert list(summary.columns) == [
        "instance",
        "best_known_makespan",
        "best_known_makespan_is_optimal",
        "best_makespan",
        "mean_makespan",
        "min_time",
        "mean_time",
        "min_gap",
        "mean_gap",
    ]

def test_read_returns_best_known_solution(summary: pd.DataFrame) -> None:
    assert list(summary["best_known_makespan"]) == [40, 50]
    assert list(summary["best_known_makespan_is_optimal"]) == [True, False]

def test_read_aggregates_makespans_and_times(summary: pd.DataFrame) -> None:
    assert list(summary["best_makespan"]) == [44, 50]
    assert list(summary["mean_makespan"]) == [46.0, 50.0]
    assert list(summary["min_time"]) == [1.0, 3.0]
    assert list(summary["mean_time"]) == [1.5, 4.0]

def test_read_computes_gaps_from_best_and_mean_makespans(summary: pd.DataFrame) -> None:
    assert list(summary["min_gap"]) == pytest.approx([0.1, 0.0])
    assert list(summary["mean_gap"]) == pytest.approx([0.15, 0.0])
