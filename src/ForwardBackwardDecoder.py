from numba import njit, prange
from src.BaseDecoder import BaseDecoder
from src.Instance import Instance
from src.scheduling import _forward_backward_improvement, schedule_arrays, warm_up_schedule_arrays
from src.types import Chromosome, Fitness, Population
import numpy as np

class ForwardBackwardDecoder(BaseDecoder):
    """Serial SGS followed by the forward-backward improvement (FBI) of Gonçalves, Resende and Mendes (2011), Sect. 2.4.

    The schedule built with the chromosome as priorities is improved by a forward pass on the reverse network and a backward
    pass on the original network. Each pass uses as priority of an activity the makespan minus its finish time in the
    previous pass. The chromosome is returned unchanged.

    The population is decoded in parallel. Creating the decoder compiles the numba functions (or loads them from the cache),
    so that the compilation time is not measured as part of a run.
    """

    NUM_SCHEDULES_PER_DECODE = 3  # initial schedule, forward pass and backward pass

    def __init__(self) -> None:
        self._warm_up()

    def decode(self, chromosome: Chromosome, instance: Instance) -> tuple[Chromosome, int]:
        finish_times = self._forward_backward_improvement(chromosome, instance)

        return chromosome, int(finish_times[-1])

    def decode_population(self, population: Population, instance: Instance) -> tuple[Population, Fitness]:
        return population.copy(), _decode_population(population, *schedule_arrays(instance))

    def _forward_backward_improvement(self, chromosome: Chromosome, instance: Instance) -> np.ndarray:
        return _forward_backward_improvement(chromosome, *schedule_arrays(instance))

    def _warm_up(self) -> None:
        """Decodes an instance with the source, one task and the sink, which compiles every numba function."""
        arrays = warm_up_schedule_arrays()

        _forward_backward_improvement(np.zeros(1), *arrays)
        _decode_population(np.zeros((1, 1)), *arrays)

@njit(parallel=True, cache=True)
def _decode_population(population, horizon, durations, resources, available_resources, successors, successors_offsets, predecessors, predecessors_offsets):
    fitness = np.empty(len(population), dtype=np.int64)

    for index in prange(len(population)):
        finish_times = _forward_backward_improvement(population[index], horizon, durations, resources, available_resources, successors, successors_offsets, predecessors, predecessors_offsets)
        fitness[index] = finish_times[-1]

    return fitness
