from src.BaseDecoder import BaseDecoder
from src.Instance import Instance
from src.types import Chromosome
import numpy as np

class Decoder(BaseDecoder):
    def decode(self, chromosome: Chromosome, instance: Instance) -> tuple[Chromosome, int]:
        finish_times = self._construct_active_schedule(chromosome, instance)

        return chromosome, int(finish_times[-1])

    def _construct_active_schedule(self, chromosome: Chromosome, instance: Instance) -> np.ndarray:
        total_tasks = len(chromosome) + 2

        finish_times = np.zeros(total_tasks, dtype=np.int64)
        scheduled = np.zeros(total_tasks, dtype=bool)
        available_resources = self._available_resources(instance)

        finish_times[0] = 0
        scheduled[0] = True

        for _ in range(1, total_tasks - 1):
            eligible_tasks = self._eligible_tasks(scheduled, instance)
            scheduled_finish_times = self._scheduled_finish_times(scheduled, finish_times)
            highest_priority_task = self._highest_priority_task(eligible_tasks, chromosome)

            earliest_finish_time = self._earliest_finish_time(highest_priority_task, finish_times, instance)
            finish_times[highest_priority_task] = self._finish_time(highest_priority_task, earliest_finish_time, scheduled_finish_times, available_resources, instance)

            self._consume_resources(highest_priority_task, finish_times[highest_priority_task], available_resources, instance)
            scheduled[highest_priority_task] = True

        finish_times[-1] = self._makespan(finish_times, instance)

        return finish_times

    def _eligible_tasks(self, scheduled: np.ndarray, instance: Instance) -> np.ndarray:
        num_tasks = len(scheduled)
        unscheduled_predecessors_count = np.bincount(instance.predecessors_tasks, weights=~scheduled[instance.predecessors], minlength=num_tasks)

        eligible = ~scheduled & (unscheduled_predecessors_count == 0)
        eligible[[0, -1]] = False

        return np.flatnonzero(eligible)

    def _available_resources(self, instance: Instance) -> np.ndarray:
        """Available resources before any task is scheduled: available_resources[t, k] is the capacity of resource k left at time t."""
        return np.tile(instance.available_resources, (instance.horizon, 1))

    def _consume_resources(self, task: int, finish_time: int, available_resources: np.ndarray, instance: Instance) -> None:
        available_resources[finish_time - instance.durations[task]:finish_time] -= instance.resources[task]

    def _scheduled_finish_times(self, scheduled: np.ndarray, finish_times: np.ndarray) -> np.ndarray:
        return finish_times[scheduled]

    def _highest_priority_task(self, eligible_tasks: np.ndarray, chromosome: Chromosome) -> int:
        # The chromosome has no genes for the source and the sink, so the gene of task j is chromosome[j - 1]
        return eligible_tasks[np.argmin(chromosome[eligible_tasks - 1])]

    def _earliest_finish_time(self, task: int, finish_times: np.ndarray, instance: Instance) -> int:
        predecessors = instance.predecessors[instance.predecessors_offsets[task]:instance.predecessors_offsets[task + 1]]

        return finish_times[predecessors].max() + instance.durations[task]

    def _finish_time(self, task: int, earliest_finish_time: int, scheduled_finish_times: np.ndarray, available_resources: np.ndarray, instance: Instance) -> int:
        """Earliest precedence and resource feasible finish time, trying as start times only the finish times of scheduled tasks."""
        duration = instance.durations[task]

        fits = np.all(available_resources >= instance.resources[task], axis=1)
        blocked_until = np.concatenate(([0], np.cumsum(~fits)))

        candidate_starts = scheduled_finish_times[scheduled_finish_times >= earliest_finish_time - duration]
        feasible = blocked_until[candidate_starts + duration] == blocked_until[candidate_starts]

        return candidate_starts[feasible].min() + duration

    def _makespan(self, finish_times: np.ndarray, instance: Instance) -> int:
        sink = len(finish_times) - 1

        return self._earliest_finish_time(sink, finish_times, instance)
