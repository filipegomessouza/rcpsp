from numba import njit, prange
from src.BaseDecoder import BaseDecoder
from src.Instance import Instance
from src.scheduling import _forward_backward_improvement, schedule_arrays, warm_up_schedule_arrays
from src.types import Chromosome, Fitness, Population
import numpy as np

class ChromosomeAdjustmentDecoder(BaseDecoder):
    """Forward-backward improvement followed by the chromosome adjustment of Gonçalves, Resende and Mendes (2011), Sect. 2.5.

    The genes of the chromosome are reordered to agree with the start times of the improved schedule, and the adjusted
    chromosome is returned in place of the original one.

    The population is decoded in parallel. Creating the decoder compiles the numba functions (or loads them from the cache),
    so that the compilation time is not measured as part of a run.
    """

    NUM_SCHEDULES_PER_DECODE = 3  # initial schedule, forward pass and backward pass

    def __init__(self) -> None:
        self._warm_up()

    def decode(self, chromosome: Chromosome, instance: Instance) -> tuple[Chromosome, int]:
        finish_times = _forward_backward_improvement(chromosome, *schedule_arrays(instance))

        return _adjust_chromosome(chromosome, finish_times, instance.durations), int(finish_times[-1])

    def decode_population(self, population: Population, instance: Instance) -> tuple[Population, Fitness]:
        return _decode_population(population, *schedule_arrays(instance))

    def _warm_up(self) -> None:
        """Decodes an instance with the source, one task and the sink, which compiles every numba function."""
        arrays = warm_up_schedule_arrays()

        _adjust_chromosome(np.zeros(1), _forward_backward_improvement(np.zeros(1), *arrays), arrays[1])
        _decode_population(np.zeros((1, 1)), *arrays)

@njit(parallel=True, cache=True)
def _decode_population(population, horizon, durations, resources, available_resources, successors, successors_offsets, predecessors, predecessors_offsets):
    adjusted_population = np.empty_like(population)
    fitness = np.empty(len(population), dtype=np.int64)

    for index in prange(len(population)):
        finish_times = _forward_backward_improvement(population[index], horizon, durations, resources, available_resources, successors, successors_offsets, predecessors, predecessors_offsets)
        adjusted_population[index] = _adjust_chromosome(population[index], finish_times, durations)
        fitness[index] = finish_times[-1]

    return adjusted_population, fitness

@njit(cache=True)
def _adjust_chromosome(chromosome, finish_times, durations):
    """Chromosome with the same genes, reordered so that the earlier an activity starts, the lower its gene.

    The k-th lowest gene goes to the activity with the k-th earliest start time; ties go to the lowest task, as in Fig. 9.
    """
    start_times = finish_times[1:-1] - durations[1:-1]
    start_order = np.argsort(start_times, kind="mergesort")  # stable sort, so tied tasks stay in increasing order
    sorted_genes = np.sort(chromosome)
    adjusted_chromosome = np.empty_like(chromosome)

    for rank in range(len(start_order)):
        adjusted_chromosome[start_order[rank]] = sorted_genes[rank]

    return adjusted_chromosome
