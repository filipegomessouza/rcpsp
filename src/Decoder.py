from numba import njit, prange
from src.BaseDecoder import BaseDecoder
from src.Instance import Instance
from src.types import Chromosome, Fitness, Population
import numpy as np

class Decoder(BaseDecoder):
    """Serial schedule generation scheme that builds active schedules, compiled with numba.

    The population is decoded in parallel. Creating a Decoder compiles the numba functions (or loads them from the cache),
    so that the compilation time is not measured as part of a run.
    """

    def __init__(self) -> None:
        self._warm_up()

    def decode(self, chromosome: Chromosome, instance: Instance) -> tuple[Chromosome, int]:
        finish_times = self._construct_active_schedule(chromosome, instance)

        return chromosome, int(finish_times[-1])

    def decode_population(self, population: Population, instance: Instance) -> tuple[Population, Fitness]:
        return population.copy(), _decode_population(population, *self._schedule_arrays(instance))

    def _construct_active_schedule(self, chromosome: Chromosome, instance: Instance) -> np.ndarray:
        return _construct_active_schedule(chromosome, 0, len(instance.durations) - 1, *self._schedule_arrays(instance))

    def _schedule_arrays(self, instance: Instance) -> tuple:
        """The fields of the instance used by the numba functions, which do not receive the Instance itself."""
        return (
            instance.horizon,
            instance.durations,
            instance.resources,
            instance.available_resources,
            instance.successors,
            instance.successors_offsets,
            instance.predecessors,
            instance.predecessors_offsets,
        )

    def _warm_up(self) -> None:
        """Decodes an instance with the source, one task and the sink, which compiles every numba function."""
        schedule_arrays = self._warm_up_schedule_arrays()

        _construct_active_schedule(np.zeros(1), 0, 2, *schedule_arrays)
        _decode_population(np.zeros((1, 1)), *schedule_arrays)

    def _warm_up_schedule_arrays(self) -> tuple:
        """Schedule arrays of an instance with the source, one task and the sink."""
        return (
            1,
            np.array([0, 1, 0], dtype=np.int64),
            np.array([[0], [1], [0]], dtype=np.int64),
            np.array([1], dtype=np.int64),
            np.array([1, 2], dtype=np.int64),
            np.array([0, 1, 2, 2], dtype=np.int64),
            np.array([0, 1], dtype=np.int64),
            np.array([0, 0, 1, 2], dtype=np.int64),
        )

@njit(parallel=True, cache=True)
def _decode_population(population, horizon, durations, resources, available_resources, successors, successors_offsets, predecessors, predecessors_offsets):
    fitness = np.empty(len(population), dtype=np.int64)

    for index in prange(len(population)):
        finish_times = _construct_active_schedule(population[index], 0, len(durations) - 1, horizon, durations, resources, available_resources, successors, successors_offsets, predecessors, predecessors_offsets)
        fitness[index] = finish_times[-1]

    return fitness

@njit(cache=True)
def _construct_active_schedule(priorities, source, sink, horizon, durations, resources, available_resources, successors, successors_offsets, predecessors, predecessors_offsets):
    """Serial SGS from source to sink. Swapping successors with predecessors (and source with sink) schedules the reverse network."""
    num_tasks = len(durations)

    finish_times = np.zeros(num_tasks, dtype=np.int64)
    scheduled = np.zeros(num_tasks, dtype=np.bool_)
    unscheduled_predecessors = np.diff(predecessors_offsets)
    remaining_resources = _available_resources(horizon, available_resources)

    _mark_scheduled(source, scheduled, unscheduled_predecessors, successors, successors_offsets)

    for _ in range(num_tasks - 2):
        task = _highest_priority_task(priorities, scheduled, unscheduled_predecessors)

        earliest_finish_time = _earliest_finish_time(task, finish_times, durations, predecessors, predecessors_offsets)
        finish_times[task] = _finish_time(task, earliest_finish_time, finish_times, scheduled, remaining_resources, durations, resources)

        _consume_resources(task, finish_times[task], remaining_resources, durations, resources)
        _mark_scheduled(task, scheduled, unscheduled_predecessors, successors, successors_offsets)

    finish_times[sink] = _earliest_finish_time(sink, finish_times, durations, predecessors, predecessors_offsets)

    return finish_times

@njit(cache=True)
def _available_resources(horizon, available_resources):
    """Available resources before any task is scheduled: remaining_resources[t, k] is the capacity of resource k left at time t."""
    remaining_resources = np.empty((horizon, len(available_resources)), dtype=np.int64)

    for time in range(horizon):
        remaining_resources[time] = available_resources

    return remaining_resources

@njit(cache=True)
def _mark_scheduled(task, scheduled, unscheduled_predecessors, successors, successors_offsets):
    scheduled[task] = True

    for index in range(successors_offsets[task], successors_offsets[task + 1]):
        unscheduled_predecessors[successors[index]] -= 1

@njit(cache=True)
def _highest_priority_task(priorities, scheduled, unscheduled_predecessors):
    """Eligible task (unscheduled, with every predecessor scheduled) with the lowest priority value; ties go to the lowest task.

    There are no priorities for the dummy tasks 0 and num_tasks - 1, so the priority of task j is priorities[j - 1].
    """
    highest_priority_task = -1

    for task in range(1, len(scheduled) - 1):
        if scheduled[task] or unscheduled_predecessors[task] > 0:
            continue

        if highest_priority_task == -1 or priorities[task - 1] < priorities[highest_priority_task - 1]:
            highest_priority_task = task

    return highest_priority_task

@njit(cache=True)
def _earliest_finish_time(task, finish_times, durations, predecessors, predecessors_offsets):
    latest_predecessor_finish_time = 0

    for index in range(predecessors_offsets[task], predecessors_offsets[task + 1]):
        latest_predecessor_finish_time = max(latest_predecessor_finish_time, finish_times[predecessors[index]])

    return latest_predecessor_finish_time + durations[task]

@njit(cache=True)
def _finish_time(task, earliest_finish_time, finish_times, scheduled, remaining_resources, durations, resources):
    """Earliest precedence and resource feasible finish time, trying as start times only the finish times of scheduled tasks."""
    duration = durations[task]
    earliest_start_time = earliest_finish_time - duration
    best_start_time = -1

    for scheduled_task in range(len(scheduled)):
        if not scheduled[scheduled_task]:
            continue

        start_time = finish_times[scheduled_task]

        if start_time < earliest_start_time or (best_start_time != -1 and start_time >= best_start_time):
            continue

        if _fits(task, start_time, duration, remaining_resources, resources):
            best_start_time = start_time

    if best_start_time == -1:
        raise ValueError("No resource feasible start time within the horizon.")

    return best_start_time + duration

@njit(cache=True)
def _fits(task, start_time, duration, remaining_resources, resources):
    """Whether the task fits in the remaining resources at every time from start_time to start_time + duration - 1."""
    for time in range(start_time, start_time + duration):
        if time >= len(remaining_resources):
            return False

        for resource in range(resources.shape[1]):
            if remaining_resources[time, resource] < resources[task, resource]:
                return False

    return True

@njit(cache=True)
def _consume_resources(task, finish_time, remaining_resources, durations, resources):
    for time in range(finish_time - durations[task], finish_time):
        for resource in range(resources.shape[1]):
            remaining_resources[time, resource] -= resources[task, resource]
