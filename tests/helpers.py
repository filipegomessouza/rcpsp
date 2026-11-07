import numpy as np
from src.Instance import Instance

def make_instance(num_tasks: int) -> Instance:
    """Instance with the given number of tasks, no precedences and zeroed durations and resources."""
    empty = np.zeros(0, dtype=np.int64)

    return Instance(
        name="instance",
        horizon=0,
        durations=np.zeros(num_tasks, dtype=np.int64),
        resources=np.zeros((num_tasks, 1), dtype=np.int64),
        available_resources=np.zeros(1, dtype=np.int64),
        successors=empty,
        successors_offsets=np.zeros(num_tasks + 1, dtype=np.int64),
        predecessors=empty,
        predecessors_offsets=np.zeros(num_tasks + 1, dtype=np.int64),
        predecessors_tasks=empty,
        best_known_makespan=0,
        is_proven_optimal=False,
    )
