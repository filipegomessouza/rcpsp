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
instance,run,num_generation,best_makespan,best_known_makespan,elapsed_seconds
j301_1,1,0,50,43,0.1
j301_1,1,1,47,43,0.2
j301_1,1,2,45,43,0.3
j301_1,2,0,52,43,0.1
j301_1,2,1,44,43,0.2
j302_1,1,0,60,55,0.1
j302_1,1,1,58,55,0.2
"""

# Same instances as HISTORY, but without run 2 of j301_1 and with a different best known makespan for j302_1.
OTHER_HISTORY = """\
instance,run,num_generation,best_makespan,best_known_makespan,elapsed_seconds
j301_1,1,0,49,43,0.1
j301_1,1,1,44,43,0.2
j301_1,1,2,43,43,0.3
j301_1,1,3,43,43,0.4
j302_1,1,0,59,54,0.1
"""

# Run 1 reaches 45 at generation 2 (1.5s), run 2 never reaches it and run 3 reaches it at generation 1 (0.4s) and stays there.
TTT_HISTORY = """\
instance,run,num_generation,best_makespan,best_known_makespan,elapsed_seconds
j301_1,1,0,50,43,0.5
j301_1,1,1,47,43,1.0
j301_1,1,2,45,43,1.5
j301_1,2,0,52,43,0.2
j301_1,2,1,46,43,0.6
j301_1,3,0,48,43,0.1
j301_1,3,1,45,43,0.4
j301_1,3,2,44,43,0.9
j302_1,1,0,40,38,0.1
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

@pytest.fixture
def other_history_path(tmp_path: Path) -> Path:
    path = tmp_path / "other_history.csv"
    path.write_text(OTHER_HISTORY)

    return path

def test_convergence_plot_saves_image(tmp_path: Path, history_path: Path) -> None:
    output_path = tmp_path / "plots" / "convergence.png"

    Analysis().convergence_plot({"A": history_path}, "j301_1", 1, output_path)

    assert output_path.read_bytes().startswith(b"\x89PNG")

def test_convergence_figure_plots_only_the_requested_run(history_path: Path) -> None:
    history = pd.read_csv(history_path)
    run_history = history[(history["instance"] == "j301_1") & (history["run"] == 2)]

    axes = Analysis()._convergence_figure({"A": run_history}, "j301_1").axes[0]
    best_makespan_line, best_known_line = axes.get_lines()

    assert list(best_makespan_line.get_xdata()) == [0, 1]
    assert list(best_makespan_line.get_ydata()) == [52, 44]
    assert list(best_known_line.get_ydata()) == [43, 43]
    assert axes.get_title() == "j301_1"

def test_convergence_figure_plots_one_curve_per_history_and_one_best_known_line(history_path: Path, other_history_path: Path) -> None:
    run_histories = {}
    for label, path in {"A": history_path, "B": other_history_path}.items():
        history = pd.read_csv(path)
        run_histories[label] = history[(history["instance"] == "j301_1") & (history["run"] == 1)]

    axes = Analysis()._convergence_figure(run_histories, "j301_1").axes[0]
    a_line, b_line, best_known_line = axes.get_lines()

    assert list(a_line.get_ydata()) == [50, 47, 45]
    assert list(b_line.get_ydata()) == [49, 44, 43, 43]
    assert list(best_known_line.get_ydata()) == [43, 43]
    assert [text.get_text() for text in axes.get_legend().get_texts()] == ["A", "B", "Best known makespan"]

@pytest.mark.parametrize("instance, run, missing_label", [("j303_1", 1, "A"), ("j301_1", 2, "B")])
def test_convergence_plot_rejects_history_missing_instance_or_run(tmp_path: Path, history_path: Path, other_history_path: Path, instance: str, run: int, missing_label: str) -> None:
    history_paths = {"A": history_path, "B": other_history_path}

    with pytest.raises(ValueError, match=f"'{instance}' run {run} in '{history_paths[missing_label]}'"):
        Analysis().convergence_plot(history_paths, instance, run, tmp_path / "convergence.png")

def test_convergence_plot_rejects_different_best_known_makespans(tmp_path: Path, history_path: Path, other_history_path: Path) -> None:
    with pytest.raises(ValueError, match="Different best known makespans for instance 'j302_1'"):
        Analysis().convergence_plot({"A": history_path, "B": other_history_path}, "j302_1", 1, tmp_path / "convergence.png")

@pytest.fixture
def ttt_history_path(tmp_path: Path) -> Path:
    path = tmp_path / "ttt_history.csv"
    path.write_text(TTT_HISTORY)

    return path

def test_times_to_target_returns_sorted_time_of_first_generation_reaching_target(ttt_history_path: Path) -> None:
    history = pd.read_csv(ttt_history_path)

    times = Analysis()._times_to_target(history[history["instance"] == "j301_1"], 45)

    assert list(times) == [0.4, 1.5]

def test_ttt_figure_plots_times_against_probabilities_over_all_runs() -> None:
    axes = Analysis()._ttt_figure({"A": pd.Series([0.4, 1.5])}, {"A": 3}, "j301_1", 45).axes[0]
    (line,) = axes.get_lines()

    assert list(line.get_xdata()) == [0.4, 1.5]
    assert list(line.get_ydata()) == pytest.approx([0.5 / 3, 1.5 / 3])
    assert line.get_linestyle() == "-"
    assert line.get_marker() in ("", "None")
    assert axes.get_xscale() == "log"
    assert axes.get_title() == "j301_1 - target 45"

def test_ttt_figure_keeps_label_without_reached_target_only_in_legend() -> None:
    times = {"A": pd.Series(dtype=float), "B": pd.Series([0.2]), "C": pd.Series(dtype=float)}

    axes = Analysis()._ttt_figure(times, {"A": 3, "B": 2, "C": 1}, "j301_1", 45).axes[0]
    a_line, b_line, c_line = axes.get_lines()

    assert list(a_line.get_xdata()) == []
    assert list(b_line.get_xdata()) == [0.2]
    assert list(b_line.get_ydata()) == pytest.approx([0.25])
    assert list(c_line.get_xdata()) == []
    assert [line.get_color() for line in (a_line, b_line, c_line)] == ["C0", "C1", "C2"]
    assert b_line.get_marker() == "o"
    assert [text.get_text() for text in axes.get_legend().get_texts()] == ["A (not reached)", "B", "C (not reached)"]

def test_ttt_plot_saves_image(tmp_path: Path, ttt_history_path: Path, history_path: Path) -> None:
    output_path = tmp_path / "plots" / "ttt.png"

    Analysis().ttt_plot({"A": ttt_history_path, "B": history_path}, "j301_1", 45, output_path)

    assert output_path.read_bytes().startswith(b"\x89PNG")

def test_ttt_plot_saves_image_when_no_history_reaches_target(tmp_path: Path, ttt_history_path: Path, history_path: Path) -> None:
    output_path = tmp_path / "ttt.png"

    Analysis().ttt_plot({"A": ttt_history_path, "B": history_path}, "j301_1", 43, output_path)

    assert output_path.read_bytes().startswith(b"\x89PNG")

def test_ttt_plot_rejects_history_missing_instance(tmp_path: Path, ttt_history_path: Path, history_path: Path) -> None:
    with pytest.raises(ValueError, match=f"No history for instance 'j303_1' in '{ttt_history_path}'"):
        Analysis().ttt_plot({"A": ttt_history_path, "B": history_path}, "j303_1", 45, tmp_path / "ttt.png")

def test_best_known_makespan_returns_value_common_to_all_histories(history_path: Path, ttt_history_path: Path) -> None:
    assert Analysis().best_known_makespan({"A": history_path, "B": ttt_history_path}, "j301_1") == 43

def test_best_known_makespan_rejects_different_values(history_path: Path, other_history_path: Path) -> None:
    with pytest.raises(ValueError, match="Different best known makespans for instance 'j302_1'"):
        Analysis().best_known_makespan({"A": history_path, "B": other_history_path}, "j302_1")
