from numba import njit, prange
from src.Decoder import Decoder, _construct_active_schedule
from src.Instance import Instance
from src.types import Chromosome, Fitness, Population
import numpy as np

class ForwardBackwardDecoder(Decoder):
    """Serial SGS followed by the forward-backward improvement (FBI) of Gonçalves, Resende and Mendes (2011), Sect. 2.4.

    The schedule built with the chromosome as priorities is improved by a forward pass on the reverse network and a backward
    pass on the original network. Each pass uses as priority of an activity the makespan minus its finish time in the
    previous pass. The chromosome is returned unchanged.
    """

    NUM_SCHEDULES_PER_DECODE = 3  # initial schedule, forward pass and backward pass

    def decode(self, chromosome: Chromosome, instance: Instance) -> tuple[Chromosome, int]:
        finish_times = self._forward_backward_improvement(chromosome, instance)

        return chromosome, int(finish_times[-1])

    def decode_population(self, population: Population, instance: Instance) -> tuple[Population, Fitness]:
        return population.copy(), _decode_population(population, *self._schedule_arrays(instance))

    def _forward_backward_improvement(self, chromosome: Chromosome, instance: Instance) -> np.ndarray:
        return _forward_backward_improvement(chromosome, *self._schedule_arrays(instance))

    def _warm_up(self) -> None:
        """Decodes an instance with the source, one task and the sink, which compiles every numba function."""
        super()._warm_up()
        schedule_arrays = self._warm_up_schedule_arrays()

        _forward_backward_improvement(np.zeros(1), *schedule_arrays)
        _decode_population(np.zeros((1, 1)), *schedule_arrays)

@njit(parallel=True, cache=True)
def _decode_population(population, horizon, durations, resources, available_resources, successors, successors_offsets, predecessors, predecessors_offsets):
    fitness = np.empty(len(population), dtype=np.int64)

    for index in prange(len(population)):
        finish_times = _forward_backward_improvement(population[index], horizon, durations, resources, available_resources, successors, successors_offsets, predecessors, predecessors_offsets)
        fitness[index] = finish_times[-1]

    return fitness

@njit(cache=True)
def _forward_backward_improvement(chromosome, horizon, durations, resources, available_resources, successors, successors_offsets, predecessors, predecessors_offsets):
    """Finish times of the schedule after one forward and one backward pass."""
    sink = len(durations) - 1
    priorities = np.empty(len(chromosome), dtype=np.float64)

    finish_times = _construct_active_schedule(chromosome, 0, sink, horizon, durations, resources, available_resources, successors, successors_offsets, predecessors, predecessors_offsets)

    # Forward pass: the reverse network starts at the former sink, so its makespan is the finish time of task 0
    _justification_priorities(finish_times, sink, priorities)
    finish_times = _construct_active_schedule(priorities, sink, 0, horizon, durations, resources, available_resources, predecessors, predecessors_offsets, successors, successors_offsets)

    # Backward pass on the original network
    _justification_priorities(finish_times, 0, priorities)
    return _construct_active_schedule(priorities, 0, sink, horizon, durations, resources, available_resources, successors, successors_offsets, predecessors, predecessors_offsets)

@njit(cache=True)
def _justification_priorities(finish_times, sink, priorities):
    """Priority of each activity for the next pass: the makespan (finish time of the sink) minus its finish time.

    Activities that finish last in the previous pass are scheduled first in the next one, which runs in the opposite direction.
    """
    for task in range(1, len(finish_times) - 1):
        priorities[task - 1] = finish_times[sink] - finish_times[task]
