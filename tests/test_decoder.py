from pathlib import Path
import numpy as np
import pytest
from src.BestKnownSolution import BestKnownSolution
from src.BestKnownSolutions import BestKnownSolutions
from src.Decoder import Decoder
from src.scheduling import _highest_priority_task
from src.Instance import Instance
from src.InstanceReader import InstanceReader

INSTANCES_DIR = Path(__file__).parent.parent / "instances"
LOWER_BOUNDS_DIR = Path(__file__).parent.parent / "lower_bounds"

# Project network of Fig. 1 (Gonçalves, Resende and Mendes, 2011): 9 activities and one resource with capacity 2.
# In the .sm format the source is job 1, activity j is job j + 1 and the sink is job 11.
FIGURE_1_INSTANCE = """\
************************************************************************
jobs (incl. supersource/sink ):  11
horizon                       :  46
RESOURCES
  - renewable                 :  1   R
  - nonrenewable              :  0   N
  - doubly constrained        :  0   D
************************************************************************
PRECEDENCE RELATIONS:
jobnr.    #modes  #successors   successors
   1        1          4           2   4   6   9
   2        1          1           3
   3        1          1           8
   4        1          2           5   7
   5        1          1           8
   6        1          1           7
   7        1          1          11
   8        1          1          10
   9        1          1          10
  10        1          1          11
  11        1          0
************************************************************************
REQUESTS/DURATIONS:
jobnr. mode duration  R 1
------------------------------------------------------------------------
  1      1     0       0
  2      1     4       1
  3      1     8       2
  4      1     4       1
  5      1     4       1
  6      1     2       1
  7      1     6       1
  8      1     4       2
  9      1     6       1
 10      1     8       1
 11      1     0       0
************************************************************************
RESOURCEAVAILABILITIES:
  R 1
    2
************************************************************************
"""

# Priorities that reproduce the selection order of Fig. 7: 1, 5, 2, 8, 3, 4, 6, 7, 9 (lower value = selected first).
FIGURE_7_CHROMOSOME = np.array([0.1, 0.3, 0.5, 0.6, 0.2, 0.7, 0.8, 0.4, 0.9])

# Finish times of Fig. 7, for the source, activities 1 to 9 and the sink.
FIGURE_7_FINISH_TIMES = [0, 4, 12, 16, 20, 2, 24, 28, 18, 36, 36]

@pytest.fixture
def figure_1_instance(tmp_path: Path) -> Instance:
    path = tmp_path / "figure_1.sm"
    path.write_text(FIGURE_1_INSTANCE)

    best_known_solutions = BestKnownSolutions({"figure_1": BestKnownSolution(makespan=0, is_proven_optimal=False)})

    return InstanceReader(best_known_solutions).read(path)

def assert_feasible_schedule(finish_times: np.ndarray, instance: Instance) -> None:
    start_times = finish_times - instance.durations

    assert np.all(start_times >= 0)

    for task in range(len(finish_times)):
        successors = instance.successors[instance.successors_offsets[task]:instance.successors_offsets[task + 1]]
        assert np.all(start_times[successors] >= finish_times[task])

    for time in range(finish_times[-1]):
        running = (start_times <= time) & (time < finish_times)
        assert np.all(instance.resources[running].sum(axis=0) <= instance.available_resources)

def test_construct_active_schedule_reproduces_figure_7(figure_1_instance: Instance) -> None:
    finish_times = Decoder()._construct_active_schedule(FIGURE_7_CHROMOSOME, figure_1_instance)

    assert list(finish_times) == FIGURE_7_FINISH_TIMES

def test_decode_returns_unchanged_chromosome_and_makespan(figure_1_instance: Instance) -> None:
    chromosome, makespan = Decoder().decode(FIGURE_7_CHROMOSOME, figure_1_instance)

    assert chromosome is FIGURE_7_CHROMOSOME
    assert makespan == 36

def test_highest_priority_task_is_the_eligible_one_with_lowest_gene() -> None:
    chromosome = np.array([0.9, 0.2, 0.5, 0.1])
    scheduled = np.array([True, False, False, False, False, False])
    # Task 4 has the lowest gene but is not eligible, since one of its predecessors is unscheduled
    unscheduled_predecessors = np.array([0, 0, 0, 0, 1, 2])

    assert _highest_priority_task(chromosome, scheduled, unscheduled_predecessors) == 2

def test_highest_priority_task_breaks_ties_by_lowest_task() -> None:
    chromosome = np.array([0.5, 0.2, 0.2])
    scheduled = np.array([True, False, False, False, False])
    unscheduled_predecessors = np.zeros(5, dtype=np.int64)

    assert _highest_priority_task(chromosome, scheduled, unscheduled_predecessors) == 2

def test_decode_population_matches_decode_of_each_chromosome(figure_1_instance: Instance) -> None:
    decoder = Decoder()
    population = np.random.default_rng(0).random((20, len(FIGURE_7_CHROMOSOME)))

    decoded_population, fitness = decoder.decode_population(population, figure_1_instance)

    assert np.array_equal(decoded_population, population)
    assert decoded_population is not population
    assert fitness.dtype == np.int64
    assert list(fitness) == [decoder.decode(chromosome, figure_1_instance)[1] for chromosome in population]

@pytest.mark.parametrize("path", sorted(INSTANCES_DIR.glob("*/*.sm")), ids=lambda path: path.name)
def test_construct_active_schedule_is_feasible_on_psplib_instances(path: Path) -> None:
    instance = InstanceReader(BestKnownSolutions.from_directory(LOWER_BOUNDS_DIR)).read(path)
    chromosome = np.random.default_rng(0).random(len(instance.durations) - 2)

    finish_times = Decoder()._construct_active_schedule(chromosome, instance)

    assert_feasible_schedule(finish_times, instance)
    assert Decoder().decode(chromosome, instance)[1] == finish_times[-1] == finish_times.max()
