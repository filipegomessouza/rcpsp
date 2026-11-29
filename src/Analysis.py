import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter, LogLocator, MaxNLocator, NullFormatter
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

    def convergence_plot(self, history_paths: dict[str, str | Path], instance: str, run: int, output_path: str | Path) -> None:
        """Saves, in one image, the best makespan of every generation of one run of each history,
        with the best known makespan as reference.

        history_paths maps the legend label of each curve to its history file.
        The image format is given by the extension of output_path (e.g. .png, .pdf, .svg).
        """
        run_histories = self._instance_histories(history_paths, instance, run)
        self._common_best_known_makespan(run_histories, instance)

        figure = self._convergence_figure(run_histories, instance)

        self._prepare_output(output_path)
        figure.savefig(output_path, bbox_inches="tight")  # no white margins around the axes

    def best_known_makespan(self, history_paths: dict[str, str | Path], instance: str) -> int:
        """Best known makespan of an instance, which must be the same in every history."""
        instance_histories = self._instance_histories(history_paths, instance)

        return self._common_best_known_makespan(instance_histories, instance)

    def ttt_plot(self, history_paths: dict[str, str | Path], instance: str, target_makespan: int, output_path: str | Path) -> None:
        """Saves, in one image, the time-to-target plot of an instance for each history:
        the time each run took to reach target_makespan.

        history_paths maps the legend label of each curve to its history file.
        The i-th fastest run of a history is plotted at probability (i - 0.5) / n, where n is the number of runs
        of the instance in that history. Runs that never reached the target are not plotted, but still count in n.
        A history with no run reaching the target has no curve and is labeled "(not reached)" in the legend.
        """
        instance_histories = self._instance_histories(history_paths, instance)

        times = {label: self._times_to_target(history, target_makespan) for label, history in instance_histories.items()}
        num_runs = {label: history["run"].nunique() for label, history in instance_histories.items()}

        figure = self._ttt_figure(times, num_runs, instance, target_makespan)

        self._prepare_output(output_path)
        figure.savefig(output_path, bbox_inches="tight")  # no white margins around the axes

    def _instance_histories(self, history_paths: dict[str, str | Path], instance: str, run: int | None = None) -> dict[str, pd.DataFrame]:
        """History of the instance (and of the run, when given) in each history file, by label."""
        instance_histories = {}

        for label, history_path in history_paths.items():
            history = pd.read_csv(history_path)
            selected = history["instance"] == instance
            description = f"instance '{instance}'"

            if run is not None:
                selected &= history["run"] == run
                description += f" run {run}"

            if not selected.any():
                raise ValueError(f"No history for {description} in '{history_path}'.")

            instance_histories[label] = history[selected]

        return instance_histories

    def _common_best_known_makespan(self, histories: dict[str, pd.DataFrame], instance: str) -> int:
        best_known_makespans = {label: int(history["best_known_makespan"].iloc[0]) for label, history in histories.items()}

        if len(set(best_known_makespans.values())) > 1:
            raise ValueError(f"Different best known makespans for instance '{instance}': {best_known_makespans}.")

        return next(iter(best_known_makespans.values()))

    def _gap(self, makespan: pd.Series, best_known_makespan: pd.Series) -> pd.Series:
        """(x - x*) / x*, where x is the makespan and x* the best known makespan."""
        return (makespan - best_known_makespan) / best_known_makespan

    FIGURE_SIZE = (3.6, 3.4)  # inches; small, so that the text stays legible with three plots side by side on a slide

    def _convergence_figure(self, run_histories: dict[str, pd.DataFrame], instance_name: str) -> Figure:
        figure = Figure(figsize=self.FIGURE_SIZE)
        axes = figure.subplots()

        for label, run_history in run_histories.items():
            axes.plot(run_history["num_generation"], run_history["best_makespan"], label=label)

        first_history = next(iter(run_histories.values()))
        axes.axhline(first_history["best_known_makespan"].iloc[0], linestyle="--", color="gray", label="BKS")

        axes.set_xlabel("Generation")
        axes.set_ylabel("Makespan")
        axes.xaxis.set_major_locator(MaxNLocator(integer=True))
        axes.yaxis.set_major_locator(MaxNLocator(integer=True))
        axes.set_title(f"{instance_name}")
        axes.legend(fontsize="small")

        return figure

    def _times_to_target(self, instance_history: pd.DataFrame, target_makespan: int) -> pd.Series:
        """Sorted elapsed time of the first generation of each run whose best makespan is at most target_makespan."""
        reached = instance_history[instance_history["best_makespan"] <= target_makespan]
        first_reached = reached.sort_values("num_generation").groupby("run").first()

        return first_reached["elapsed_seconds"].sort_values().reset_index(drop=True)

    def _ttt_figure(self, times: dict[str, pd.Series], num_runs: dict[str, int], instance_name: str, target_makespan: int) -> Figure:
        """One curve per label; the i-th label always gets color Ci, so a label keeps its color even when another has no curve."""
        figure = Figure(figsize=self.FIGURE_SIZE)
        axes = figure.subplots()

        for index, (label, label_times) in enumerate(times.items()):
            color = f"C{index}"

            if label_times.empty:
                axes.plot([], [], "-", color=color, label=f"{label} (not reached)")
                continue

            probabilities = (np.arange(1, len(label_times) + 1) - 0.5) / num_runs[label]
            # A single point has no line to draw, so it gets a marker to stay visible.
            marker = "o" if len(label_times) == 1 else ""
            axes.plot(label_times, probabilities, "-", marker=marker, color=color, label=label)

        axes.set_xscale("log")
        axes.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        axes.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        axes.xaxis.set_minor_formatter(NullFormatter())
        axes.set_xlabel("Time to target (s)")
        axes.set_ylabel("Cumulative probability")
        axes.set_ylim(0, 1)
        axes.set_title(f"{instance_name} - target {target_makespan}")
        axes.legend(fontsize="small")

        return figure

    def _prepare_output(self, output_path: str | Path) -> None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
