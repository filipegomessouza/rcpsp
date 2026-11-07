import pandas as pd
from pathlib import Path

class Analysis:
    """Summarizes the runs recorded by the Runner, one row per instance, and saves the summary as a CSV file."""

    def grouped_results(self, path: str | Path, output_path: str | Path) -> pd.DataFrame:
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

        self._save(summary, output_path)

        return summary

    def _gap(self, makespan: pd.Series, best_known_makespan: pd.Series) -> pd.Series:
        """(x - x*) / x*, where x is the makespan and x* the best known makespan."""
        return (makespan - best_known_makespan) / best_known_makespan

    def _save(self, summary: pd.DataFrame, output_path: str | Path) -> None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(output_path, index=False)
