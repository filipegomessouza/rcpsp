import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from pathlib import Path

class Analysis:
    """Summarizes and plots the runs recorded by the Runner."""

    def grouped_results(self, path: str | Path, output_path: str | Path) -> pd.DataFrame:
        """Returns one row per instance and saves it as a CSV file."""
        runs = pd.read_csv(path)

        summary = runs.groupby("instance", sort=False).agg(
            best_known_makespan=("best_known_makespan", "first"),
            best_known_makespan_is_optimal=("is_proven_optimal", "first"),
            best_makespan=("makespan", "min"),
            mean_makespan=("makespan", "mean"),
            min_time=("time_seconds", "min"),
            mean_time=("time_seconds", "mean"),
        ).reset_index()

        summary["min_gap"] = self._gap(summary["best_makespan"], summary["best_known_makespan"])
        summary["mean_gap"] = self._gap(summary["mean_makespan"], summary["best_known_makespan"])

        self._prepare_output(output_path)
        summary.to_csv(output_path, index=False)

        return summary

    def convergence_plot(self, history_path: str | Path, instance: str, run: int, output_path: str | Path) -> None:
        """Saves the best makespan of every generation of one run, with the best known makespan as reference.

        The image format is given by the extension of output_path (e.g. .png, .pdf, .svg).
        """
        history = pd.read_csv(history_path)
        run_history = history[(history["instance"] == instance) & (history["run"] == run)]

        if run_history.empty:
            raise ValueError(f"No history for instance '{instance}' run {run}.")

        figure = self._convergence_figure(run_history, instance, run)

        self._prepare_output(output_path)
        figure.savefig(output_path)

    def _gap(self, makespan: pd.Series, best_known_makespan: pd.Series) -> pd.Series:
        """(x - x*) / x*, where x is the makespan and x* the best known makespan."""
        return (makespan - best_known_makespan) / best_known_makespan

    def _convergence_figure(self, run_history: pd.DataFrame, instance_name: str, run: int) -> Figure:
        figure = Figure()
        axes = figure.subplots()

        axes.plot(run_history["num_generation"], run_history["best_makespan"], label="Best makespan")
        axes.axhline(run_history["best_known_makespan"].iloc[0], linestyle="--", color="gray", label="Best known makespan")

        axes.set_xlabel("Generation")
        axes.set_ylabel("Makespan")
        axes.yaxis.set_major_locator(MaxNLocator(integer=True))
        axes.set_title(f"{instance_name}")
        axes.legend()

        return figure

    def _prepare_output(self, output_path: str | Path) -> None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
