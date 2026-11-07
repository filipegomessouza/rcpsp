import numpy as np
import numpy.typing as npt
from pathlib import Path
from src.BestKnownSolutions import BestKnownSolutions
from src.Instance import Instance

class InstanceReader:
    """Reads single-mode RCPSP instances in the PSPLIB .sm format.

    The best known solution is looked up by the file name without extension (e.g. 'j301_1').
    """

    def __init__(self, best_known_solutions: BestKnownSolutions):
        self._best_known_solutions = best_known_solutions

    def read(self, path: str | Path) -> Instance:
        name = Path(path).stem
        lines = [line.strip() for line in Path(path).read_text().splitlines()]

        num_tasks = self._read_header_value(lines, "jobs (incl. supersource/sink )")
        self._validate_num_tasks(num_tasks)
        horizon = self._read_header_value(lines, "horizon")
        num_resources = self._read_header_value(lines, "- renewable")
        self._validate_only_renewable_resources(lines)

        successors_by_task = self._read_precedences(lines, num_tasks)
        durations, resources = self._read_requests(lines, num_tasks, num_resources)
        available_resources = self._read_available_resources(lines, num_resources)

        predecessors_by_task = self._invert_precedences(successors_by_task)
        successors, successors_offsets = self._to_csr(successors_by_task)
        predecessors, predecessors_offsets = self._to_csr(predecessors_by_task)
        predecessors_tasks = self._csr_owners(predecessors_offsets)
        best_known = self._best_known_solutions.get(name)

        return Instance(
            name=name,
            horizon=horizon,
            durations=durations,
            resources=resources,
            available_resources=available_resources,
            successors=successors,
            successors_offsets=successors_offsets,
            predecessors=predecessors,
            predecessors_offsets=predecessors_offsets,
            predecessors_tasks=predecessors_tasks,
            best_known_makespan=best_known.makespan,
            is_proven_optimal=best_known.is_proven_optimal,
        )

    def _read_header_value(self, lines: list[str], key: str) -> int:
        for line in lines:
            if line.startswith(key):
                return int(line.split(":")[1].split()[0])

        raise ValueError(f"Header '{key}' not found.")

    def _validate_num_tasks(self, num_tasks: int) -> None:
        if num_tasks < 3:
            raise ValueError(f"The instance must have at least 3 tasks (source, sink and one real task), but has {num_tasks}.")

    def _validate_only_renewable_resources(self, lines: list[str]) -> None:
        for key in ("- nonrenewable", "- doubly constrained"):
            if self._read_header_value(lines, key) != 0:
                raise ValueError(f"Only renewable resources are supported, but the instance has '{key}' resources.")

    def _read_section_rows(self, lines: list[str], header: str) -> list[list[int]]:
        """Returns the numeric rows of a section, skipping its column titles and separators."""
        start = lines.index(header) + 1
        rows = []

        for line in lines[start:]:
            if line.startswith("*"):
                break

            tokens = line.split()

            if tokens and tokens[0].isdigit():
                rows.append([int(token) for token in tokens])

        return rows

    def _read_precedences(self, lines: list[str], num_tasks: int) -> list[list[int]]:
        rows = self._read_section_rows(lines, "PRECEDENCE RELATIONS:")
        self._validate_task_rows(rows, num_tasks, "PRECEDENCE RELATIONS")

        successors_by_task = []

        for task_number, num_modes, num_successors, *successors in rows:
            self._validate_single_mode(task_number, num_modes)

            if len(successors) != num_successors:
                raise ValueError(f"Task {task_number} declares {num_successors} successors but lists {len(successors)}.")

            if any(not 1 <= successor <= num_tasks for successor in successors):
                raise ValueError(f"Task {task_number} has a successor outside the range 1 to {num_tasks}.")

            successors_by_task.append([successor - 1 for successor in successors])

        return successors_by_task

    def _read_requests(self, lines: list[str], num_tasks: int, num_resources: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        rows = self._read_section_rows(lines, "REQUESTS/DURATIONS:")
        self._validate_task_rows(rows, num_tasks, "REQUESTS/DURATIONS")

        durations = np.empty(num_tasks, dtype=np.int64)
        resources = np.empty((num_tasks, num_resources), dtype=np.int64)

        for index, (task_number, mode, duration, *task_resources) in enumerate(rows):
            self._validate_single_mode(task_number, mode)

            if len(task_resources) != num_resources:
                raise ValueError(f"Task {task_number} has {len(task_resources)} resources, expected {num_resources}.")

            durations[index] = duration
            resources[index] = task_resources

        return durations, resources

    def _read_available_resources(self, lines: list[str], num_resources: int) -> npt.NDArray[np.int64]:
        rows = self._read_section_rows(lines, "RESOURCEAVAILABILITIES:")

        if len(rows) != 1 or len(rows[0]) != num_resources:
            raise ValueError(f"RESOURCEAVAILABILITIES must have one row with {num_resources} available resources.")

        return np.array(rows[0], dtype=np.int64)

    def _validate_task_rows(self, rows: list[list[int]], num_tasks: int, section: str) -> None:
        task_numbers = [row[0] for row in rows]

        if task_numbers != list(range(1, num_tasks + 1)):
            raise ValueError(f"{section} must list tasks 1 to {num_tasks} in order.")

    def _validate_single_mode(self, task_number: int, num_modes: int) -> None:
        if num_modes != 1:
            raise ValueError(f"Only single-mode instances are supported, but task {task_number} has mode {num_modes}.")

    def _invert_precedences(self, successors_by_task: list[list[int]]) -> list[list[int]]:
        predecessors_by_task = [[] for _ in successors_by_task]

        for task, successors in enumerate(successors_by_task):
            for successor in successors:
                predecessors_by_task[successor].append(task)

        return predecessors_by_task

    def _to_csr(self, adjacency: list[list[int]]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        offsets = np.zeros(len(adjacency) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(neighbors) for neighbors in adjacency])
        values = np.array([neighbor for neighbors in adjacency for neighbor in neighbors], dtype=np.int64)

        return values, offsets

    def _csr_owners(self, offsets: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        """Returns, for each CSR value, the index of the row (task) it belongs to."""
        return np.repeat(np.arange(len(offsets) - 1, dtype=np.int64), np.diff(offsets))
