from pathlib import Path
import numpy as np
import pytest
from src.BestKnownSolutions import BestKnownSolutions
from src.ChromosomeAdjustmentDecoder import ChromosomeAdjustmentDecoder, _adjust_chromosome
from src.Decoder import Decoder
from src.ForwardBackwardDecoder import ForwardBackwardDecoder
from src.Instance import Instance
from src.InstanceReader import InstanceReader
from tests.test_decoder import FIGURE_7_CHROMOSOME, INSTANCES_DIR, LOWER_BOUNDS_DIR, figure_1_instance  # noqa: F401
from tests.test_forward_backward_decoder import FIGURE_8C_FINISH_TIMES

# Corrected chromosome of Fig. 9, whose gene order follows the start times of the schedule of Fig. 8c.
FIGURE_9_CHROMOSOME = [0.1, 0.3, 0.2, 0.4, 0.6, 0.8, 0.7, 0.5, 0.9]

def test_adjust_chromosome_reproduces_figure_9(figure_1_instance: Instance) -> None:
    adjusted_chromosome = _adjust_chromosome(FIGURE_7_CHROMOSOME, np.array(FIGURE_8C_FINISH_TIMES), figure_1_instance.durations)

    assert list(adjusted_chromosome) == FIGURE_9_CHROMOSOME

def test_adjust_chromosome_breaks_start_time_ties_by_lowest_task() -> None:
    chromosome = np.array([0.9, 0.1, 0.5])
    finish_times = np.array([0, 3, 3, 3, 3])
    durations = np.array([0, 1, 1, 1, 0])

    assert list(_adjust_chromosome(chromosome, finish_times, durations)) == [0.1, 0.5, 0.9]

def test_decode_returns_adjusted_chromosome_and_improved_makespan(figure_1_instance: Instance) -> None:
    chromosome = FIGURE_7_CHROMOSOME.copy()

    adjusted_chromosome, makespan = ChromosomeAdjustmentDecoder().decode(chromosome, figure_1_instance)

    assert list(adjusted_chromosome) == FIGURE_9_CHROMOSOME
    assert makespan == 30
    assert np.array_equal(chromosome, FIGURE_7_CHROMOSOME)

def test_decoder_counts_three_schedules_per_decode() -> None:
    assert ChromosomeAdjustmentDecoder.NUM_SCHEDULES_PER_DECODE == 3

def test_decode_population_matches_decode_of_each_chromosome(figure_1_instance: Instance) -> None:
    decoder = ChromosomeAdjustmentDecoder()
    population = np.random.default_rng(0).random((20, len(FIGURE_7_CHROMOSOME)))
    original_population = population.copy()

    adjusted_population, fitness = decoder.decode_population(population, figure_1_instance)
    decoded = [decoder.decode(chromosome, figure_1_instance) for chromosome in population]

    assert np.array_equal(population, original_population)
    assert np.array_equal(adjusted_population, [chromosome for chromosome, _ in decoded])
    assert fitness.dtype == np.int64
    assert list(fitness) == [makespan for _, makespan in decoded]

@pytest.mark.parametrize("path", sorted(INSTANCES_DIR.glob("*/*.sm")), ids=lambda path: path.name)
def test_adjusted_chromosome_agrees_with_the_improved_schedule_on_psplib_instances(path: Path) -> None:
    instance = InstanceReader(BestKnownSolutions.from_directory(LOWER_BOUNDS_DIR)).read(path)
    chromosome = np.random.default_rng(0).random(len(instance.durations) - 2)

    adjusted_chromosome, makespan = ChromosomeAdjustmentDecoder().decode(chromosome, instance)
    finish_times = ForwardBackwardDecoder()._forward_backward_improvement(chromosome, instance)
    start_times = (finish_times - instance.durations)[1:-1]

    assert makespan == finish_times[-1]
    assert np.array_equal(np.sort(adjusted_chromosome), np.sort(chromosome))
    assert np.array_equal(np.argsort(adjusted_chromosome, kind="stable"), np.argsort(start_times, kind="stable"))
    # The serial SGS with priorities ordered by the start times of a schedule never gets a longer makespan than it
    assert Decoder().decode(adjusted_chromosome, instance)[1] <= makespan
