from numba import njit, prange
from src.BaseDecoder import BaseDecoder
from src.Instance import Instance
from src.scheduling import _construct_active_schedule, schedule_arrays, warm_up_schedule_arrays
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
        return population.copy(), _decode_population(population, *schedule_arrays(instance))

    def _construct_active_schedule(self, chromosome: Chromosome, instance: Instance) -> np.ndarray:
        return _construct_active_schedule(chromosome, 0, len(instance.durations) - 1, *schedule_arrays(instance))

    def _warm_up(self) -> None:
        """Decodes an instance with the source, one task and the sink, which compiles every numba function."""
        arrays = warm_up_schedule_arrays()

        _construct_active_schedule(np.zeros(1), 0, 2, *arrays)
        _decode_population(np.zeros((1, 1)), *arrays)

@njit(parallel=True, cache=True)
def _decode_population(population, horizon, durations, resources, available_resources, successors, successors_offsets, predecessors, predecessors_offsets):
    fitness = np.empty(len(population), dtype=np.int64)

    for index in prange(len(population)):
        finish_times = _construct_active_schedule(population[index], 0, len(durations) - 1, horizon, durations, resources, available_resources, successors, successors_offsets, predecessors, predecessors_offsets)
        fitness[index] = finish_times[-1]

    return fitness
