import csv
import time
import numpy as np
from pathlib import Path
from src.Brkga import Brkga
from src.Instance import Instance
from src.Validator import Validator

class Runner:
    """Runs the BRKGA several times on each instance and records every run as a row of a CSV file.

    Each run uses its own seed: base_seed for the first run, incremented by one for every following run (across instances).
    """

    COLUMNS = ["instance", "run", "seed", "makespan", "time_seconds", "best_known_makespan", "is_proven_optimal"]

    def __init__(self, brkga: Brkga, num_runs: int, base_seed: int):
        Validator().validate_positive_integer(num_runs, "num_runs")

        self._brkga = brkga
        self._num_runs = num_runs
        self._base_seed = base_seed

    def run(self, instances: list[Instance], output_path: str | Path) -> None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self.COLUMNS)
            writer.writeheader()
            seed = self._base_seed

            for instance in instances:
                for run in range(1, self._num_runs + 1):
                    row = self._run_once(instance, run, seed)
                    writer.writerow(row)
                    file.flush()

                    print(f"{instance.name} run {run}/{self._num_runs}: makespan={row['makespan']} time={row['time_seconds']:.2f}s")
                    seed += 1

    def _run_once(self, instance: Instance, run: int, seed: int) -> dict[str, object]:
        started_at = time.perf_counter()
        _, makespan = self._brkga.run(instance, np.random.default_rng(seed))
        time_seconds = time.perf_counter() - started_at

        return {
            "instance": instance.name,
            "run": run,
            "seed": seed,
            "makespan": makespan,
            "time_seconds": time_seconds,
            "best_known_makespan": instance.best_known_makespan,
            "is_proven_optimal": instance.is_proven_optimal,
        }
