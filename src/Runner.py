import csv
import time
import numpy as np
from pathlib import Path
from typing import Optional
from src.Brkga import Brkga
from src.Instance import Instance
from src.Validator import Validator

class Runner:
    """Runs the BRKGA several times on each instance and records every run as a row of a CSV file.

    Each run uses its own seed: base_seed for the first run, incremented by one for every following run (across instances).
    When a history path is given, the best makespan of every generation of every run is also recorded in a second CSV file.
    """

    COLUMNS = ["instance", "run", "seed", "makespan", "time_seconds", "best_known_makespan", "is_proven_optimal"]
    HISTORY_COLUMNS = ["instance", "run", "num_generation", "best_makespan", "best_known_makespan", "elapsed_seconds"]

    def __init__(self, brkga: Brkga, num_runs: int, base_seed: int):
        Validator().validate_positive_integer(num_runs, "num_runs")

        self._brkga = brkga
        self._num_runs = num_runs
        self._base_seed = base_seed

    def run(self, instances: list[Instance], output_path: str | Path, history_path: Optional[str | Path] = None) -> None:
        self._create_csv(output_path, self.COLUMNS)

        if history_path is not None:
            self._create_csv(history_path, self.HISTORY_COLUMNS)

        seed = self._base_seed

        for instance in instances:
            for run in range(1, self._num_runs + 1):
                row, history_rows = self._run_once(instance, run, seed, record_history=history_path is not None)
                self._append_csv(output_path, self.COLUMNS, [row])

                if history_path is not None:
                    self._append_csv(history_path, self.HISTORY_COLUMNS, history_rows)

                print(f"{instance.name} run {run}/{self._num_runs}: makespan={row['makespan']} time={row['time_seconds']:.2f}s")
                seed += 1

    def _create_csv(self, path: str | Path, columns: list[str]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", newline="") as file:
            csv.DictWriter(file, fieldnames=columns).writeheader()

    def _append_csv(self, path: str | Path, columns: list[str], rows: list[dict[str, object]]) -> None:
        with Path(path).open("a", newline="") as file:
            csv.DictWriter(file, fieldnames=columns).writerows(rows)

    def _run_once(self, instance: Instance, run: int, seed: int, record_history: bool) -> tuple[dict[str, object], list[dict[str, object]]]:
        history: list[tuple[int, int, float]] = []
        started_at = time.perf_counter()

        def on_generation(num_generation: int, best_makespan: int) -> None:
            history.append((num_generation, best_makespan, time.perf_counter() - started_at))

        _, makespan = self._brkga.run(instance, np.random.default_rng(seed), on_generation if record_history else None)
        time_seconds = time.perf_counter() - started_at

        row = {
            "instance": instance.name,
            "run": run,
            "seed": seed,
            "makespan": makespan,
            "time_seconds": time_seconds,
            "best_known_makespan": instance.best_known_makespan,
            "is_proven_optimal": instance.is_proven_optimal,
        }

        history_rows = [
            {
                "instance": instance.name,
                "run": run,
                "num_generation": num_generation,
                "best_makespan": best_makespan,
                "best_known_makespan": instance.best_known_makespan,
                "elapsed_seconds": elapsed_seconds,
            }
            for num_generation, best_makespan, elapsed_seconds in history
        ]

        return row, history_rows
