from pathlib import Path
import numpy as np
import pytest
from src.BestKnownSolutions import BestKnownSolutions
from src.Decoder import Decoder
from src.ForwardBackwardDecoder import ForwardBackwardDecoder
from src.Instance import Instance
from src.InstanceReader import InstanceReader
from src.scheduling import _construct_active_schedule, _justification_priorities
from tests.test_decoder import FIGURE_7_CHROMOSOME, FIGURE_7_FINISH_TIMES, INSTANCES_DIR, LOWER_BOUNDS_DIR, assert_feasible_schedule, figure_1_instance  # noqa: F401

# Finish times of the forward pass of Fig. 8b on the reverse network (task 0 is its sink, task 10 its source).
# Mirrored with the makespan 36 of Fig. 7 (start time = 36 - finish time) they give the schedule drawn in Fig. 8b.
FIGURE_8B_REVERSE_FINISH_TIMES = [32, 32, 28, 20, 16, 8, 6, 12, 18, 8, 0]

# Finish times of Fig. 8c, after the forward and backward passes, for the source, activities 1 to 9 and the sink.
FIGURE_8C_FINISH_TIMES = [0, 4, 12, 4, 16, 18, 28, 22, 18, 30, 30]

def test_justification_priorities_are_makespan_minus_finish_time() -> None:
    finish_times = np.array([0, 4, 12, 7, 12])
    priorities = np.empty(3)

    _justification_priorities(finish_times, 4, priorities)

    assert list(priorities) == [8, 0, 5]

def test_forward_pass_on_reverse_network_reproduces_figure_8b(figure_1_instance: Instance) -> None:
    instance = figure_1_instance
    priorities = 36 - np.array(FIGURE_7_FINISH_TIMES[1:-1], dtype=np.float64)
    sink = len(instance.durations) - 1

    finish_times = _construct_active_schedule(
        priorities, sink, 0, instance.horizon, instance.durations, instance.resources, instance.available_resources,
        instance.predecessors, instance.predecessors_offsets, instance.successors, instance.successors_offsets,
    )

    assert list(finish_times) == FIGURE_8B_REVERSE_FINISH_TIMES

def test_forward_backward_improvement_reproduces_figure_8c(figure_1_instance: Instance) -> None:
    finish_times = ForwardBackwardDecoder()._forward_backward_improvement(FIGURE_7_CHROMOSOME, figure_1_instance)

    assert list(finish_times) == FIGURE_8C_FINISH_TIMES

def test_decode_returns_unchanged_chromosome_and_improved_makespan(figure_1_instance: Instance) -> None:
    chromosome, makespan = ForwardBackwardDecoder().decode(FIGURE_7_CHROMOSOME, figure_1_instance)

    assert chromosome is FIGURE_7_CHROMOSOME
    assert makespan == 30

def test_decoder_counts_three_schedules_per_decode() -> None:
    assert ForwardBackwardDecoder.NUM_SCHEDULES_PER_DECODE == 3
    assert Decoder.NUM_SCHEDULES_PER_DECODE == 1

def test_decode_population_matches_decode_of_each_chromosome(figure_1_instance: Instance) -> None:
    decoder = ForwardBackwardDecoder()
    population = np.random.default_rng(0).random((20, len(FIGURE_7_CHROMOSOME)))

    decoded_population, fitness = decoder.decode_population(population, figure_1_instance)

    assert np.array_equal(decoded_population, population)
    assert decoded_population is not population
    assert fitness.dtype == np.int64
    assert list(fitness) == [decoder.decode(chromosome, figure_1_instance)[1] for chromosome in population]

@pytest.mark.parametrize("path", sorted(INSTANCES_DIR.glob("*/*.sm")), ids=lambda path: path.name)
def test_forward_backward_improvement_is_feasible_and_never_worse_on_psplib_instances(path: Path) -> None:
    instance = InstanceReader(BestKnownSolutions.from_directory(LOWER_BOUNDS_DIR)).read(path)
    chromosome = np.random.default_rng(0).random(len(instance.durations) - 2)

    finish_times = ForwardBackwardDecoder()._forward_backward_improvement(chromosome, instance)

    assert_feasible_schedule(finish_times, instance)
    assert finish_times[-1] == finish_times.max()
    assert finish_times[-1] <= Decoder().decode(chromosome, instance)[1]
