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

HISTORY = """\
instance,run,num_generation,best_makespan,best_known_makespan
j301_1,1,0,50,43
j301_1,1,1,47,43
j301_1,1,2,45,43
j301_1,2,0,52,43
j301_1,2,1,44,43
j302_1,1,0,60,55
j302_1,1,1,58,55
"""

@pytest.fixture
def summary(tmp_path: Path) -> pd.DataFrame:
    path = tmp_path / "runs.csv"
    path.write_text(RUNS)

    return Analysis().grouped_results(path, tmp_path / "results" / "summary.csv")

def test_grouped_results_returns_one_row_per_instance_in_file_order(summary: pd.DataFrame) -> None:
    assert list(summary["instance"]) == ["j302_1", "j301_1"]

def test_grouped_results_returns_expected_columns(summary: pd.DataFrame) -> None:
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

def test_grouped_results_returns_best_known_solution(summary: pd.DataFrame) -> None:
    assert list(summary["best_known_makespan"]) == [40, 50]
    assert list(summary["best_known_makespan_is_optimal"]) == [True, False]

def test_grouped_results_aggregates_makespans_and_times(summary: pd.DataFrame) -> None:
    assert list(summary["best_makespan"]) == [44, 50]
    assert list(summary["mean_makespan"]) == [46.0, 50.0]
    assert list(summary["min_time"]) == [1.0, 3.0]
    assert list(summary["mean_time"]) == [1.5, 4.0]

def test_grouped_results_computes_gaps_from_best_and_mean_makespans(summary: pd.DataFrame) -> None:
    assert list(summary["min_gap"]) == pytest.approx([0.1, 0.0])
    assert list(summary["mean_gap"]) == pytest.approx([0.15, 0.0])

def test_grouped_results_saves_summary_as_csv(tmp_path: Path, summary: pd.DataFrame) -> None:
    saved = pd.read_csv(tmp_path / "results" / "summary.csv")

    pd.testing.assert_frame_equal(saved, summary)

def test_grouped_results_overwrites_existing_summary(tmp_path: Path) -> None:
    path = tmp_path / "runs.csv"
    path.write_text(RUNS)
    output_path = tmp_path / "summary.csv"
    output_path.write_text("old content")

    Analysis().grouped_results(path, output_path)

    assert len(pd.read_csv(output_path)) == 2

@pytest.fixture
def history_path(tmp_path: Path) -> Path:
    path = tmp_path / "history.csv"
    path.write_text(HISTORY)

    return path

def test_convergence_plot_saves_image(tmp_path: Path, history_path: Path) -> None:
    output_path = tmp_path / "plots" / "convergence.png"

    Analysis().convergence_plot(history_path, "j301_1", 1, output_path)

    assert output_path.read_bytes().startswith(b"\x89PNG")

def test_convergence_figure_plots_only_the_requested_run(history_path: Path) -> None:
    history = pd.read_csv(history_path)
    run_history = history[(history["instance"] == "j301_1") & (history["run"] == 2)]

    axes = Analysis()._convergence_figure(run_history, "j301_1", 2).axes[0]
    best_makespan_line, best_known_line = axes.get_lines()

    assert list(best_makespan_line.get_xdata()) == [0, 1]
    assert list(best_makespan_line.get_ydata()) == [52, 44]
    assert list(best_known_line.get_ydata()) == [43, 43]
    assert axes.get_title() == "j301_1 - run 2"

@pytest.mark.parametrize("instance, run", [("j303_1", 1), ("j302_1", 2)])
def test_convergence_plot_rejects_missing_instance_or_run(tmp_path: Path, history_path: Path, instance: str, run: int) -> None:
    with pytest.raises(ValueError, match=f"'{instance}' run {run}"):
        Analysis().convergence_plot(history_path, instance, run, tmp_path / "convergence.png")
