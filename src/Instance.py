from typing import NamedTuple
import numpy as np
import numpy.typing as npt

class Instance(NamedTuple):
    """Single-mode RCPSP instance as a struct of arrays. Tasks are 0-indexed, including the dummy source and sink.

    Precedences are stored in CSR format: the successors of task i are successors[successors_offsets[i]:successors_offsets[i + 1]].
    predecessors_tasks[k] is the task that has predecessors[k] as a predecessor.
    """
    name: str                                   # file name without extension (e.g. 'j301_1')
    horizon: int
    durations: npt.NDArray[np.int64]            # (num_tasks,)
    resources: npt.NDArray[np.int64]            # (num_tasks, num_resources)
    available_resources: npt.NDArray[np.int64]  # (num_resources,)
    successors: npt.NDArray[np.int64]           # (num_precedences,)
    successors_offsets: npt.NDArray[np.int64]   # (num_tasks + 1,)
    predecessors: npt.NDArray[np.int64]         # (num_precedences,)
    predecessors_offsets: npt.NDArray[np.int64] # (num_tasks + 1,)
    predecessors_tasks: npt.NDArray[np.int64]   # (num_precedences,)
    best_known_makespan: int                    # upper bound; equals the optimal makespan when is_proven_optimal
    is_proven_optimal: bool
