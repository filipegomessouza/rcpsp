from pathlib import Path
import numpy as np
import pytest
from src.BestKnownSolution import BestKnownSolution
from src.BestKnownSolutions import BestKnownSolutions
from src.InstanceReader import InstanceReader
from src.Instance import Instance

INSTANCES_DIR = Path(__file__).parent.parent / "instances"
LOWER_BOUNDS_DIR = Path(__file__).parent.parent / "lower_bounds"

SAMPLE_INSTANCE = """\
************************************************************************
file with basedata            : sample.bas
initial value random generator: 1
************************************************************************
projects                      :  1
jobs (incl. supersource/sink ):  5
horizon                       :  12
RESOURCES
  - renewable                 :  2   R
  - nonrenewable              :  0   N
  - doubly constrained        :  0   D
************************************************************************
PROJECT INFORMATION:
pronr.  #jobs rel.date duedate tardcost  MPM-Time
    1      3      0        7        0        7
************************************************************************
PRECEDENCE RELATIONS:
jobnr.    #modes  #successors   successors
   1        1          2           2   3
   2        1          1           4
   3        1          1           4
   4        1          1           5
   5        1          0
************************************************************************
REQUESTS/DURATIONS:
jobnr. mode duration  R 1  R 2
------------------------------------------------------------------------
  1      1     0       0    0
  2      1     3       2    1
  3      1     4       1    3
  4      1     5       0    2
  5      1     0       0    0
************************************************************************
RESOURCEAVAILABILITIES:
  R 1  R 2
    3    4
************************************************************************
"""

def make_reader() -> InstanceReader:
    return InstanceReader(BestKnownSolutions({"j301_1": BestKnownSolution(makespan=7, is_proven_optimal=True)}))

def write_instance(tmp_path: Path, content: str, name: str = "j301_1.sm") -> Path:
    path = tmp_path / name
    path.write_text(content)

    return path

def neighbors(values: np.ndarray, offsets: np.ndarray, task: int) -> list[int]:
    return list(values[offsets[task]:offsets[task + 1]])

@pytest.fixture
def instance(tmp_path: Path) -> Instance:
    return make_reader().read(write_instance(tmp_path, SAMPLE_INSTANCE))

def test_read_returns_name(instance: Instance) -> None:
    assert instance.name == "j301_1"

def test_read_returns_horizon(instance: Instance) -> None:
    assert instance.horizon == 12

def test_read_returns_durations_and_resources(instance: Instance) -> None:
    assert list(instance.durations) == [0, 3, 4, 5, 0]
    assert instance.resources.tolist() == [[0, 0], [2, 1], [1, 3], [0, 2], [0, 0]]

def test_read_returns_available_resources(instance: Instance) -> None:
    assert list(instance.available_resources) == [3, 4]

def test_read_returns_zero_indexed_successors(instance: Instance) -> None:
    successors = [neighbors(instance.successors, instance.successors_offsets, task) for task in range(5)]

    assert successors == [[1, 2], [3], [3], [4], []]

def test_read_returns_zero_indexed_predecessors(instance: Instance) -> None:
    predecessors = [neighbors(instance.predecessors, instance.predecessors_offsets, task) for task in range(5)]

    assert predecessors == [[], [0], [0], [1, 2], [3]]

def test_read_returns_task_of_each_predecessor_entry(instance: Instance) -> None:
    assert list(instance.predecessors_tasks) == [1, 2, 3, 3, 4]

def test_read_returns_best_known_solution(instance: Instance) -> None:
    assert instance.best_known_makespan == 7
    assert instance.is_proven_optimal

def test_read_rejects_instance_without_best_known_solution(tmp_path: Path) -> None:
    path = write_instance(tmp_path, SAMPLE_INSTANCE, name="j302_1.sm")

    with pytest.raises(ValueError, match="j302_1"):
        make_reader().read(path)

def test_read_returns_int64_arrays(instance: Instance) -> None:
    arrays = [value for value in instance if isinstance(value, np.ndarray)]

    assert len(arrays) == 8
    assert all(array.dtype == np.int64 for array in arrays)

@pytest.mark.parametrize("old, new, message", [
    ("  - nonrenewable              :  0   N", "  - nonrenewable              :  1   N", "renewable resources"),
    ("   2        1          1           4", "   2        2          1           4", "single-mode"),
    ("   2        1          1           4", "   2        1          2           4", "declares 2 successors"),
    ("   2        1          1           4", "   2        1          1           9", "outside the range"),
    ("  3      1     4       1    3", "  3      1     4       1", "has 1 resources, expected 2"),
    ("  4      1     5       0    2", "  6      1     5       0    2", "tasks 1 to 5 in order"),
    ("    3    4", "    3", "RESOURCEAVAILABILITIES"),
    ("horizon                       :  12\n", "", "horizon"),
    ("jobs (incl. supersource/sink ):  5", "jobs (incl. supersource/sink ):  2", "at least 3 tasks"),
])
def test_read_rejects_invalid_instances(tmp_path: Path, old: str, new: str, message: str) -> None:
    assert old in SAMPLE_INSTANCE
    path = write_instance(tmp_path, SAMPLE_INSTANCE.replace(old, new))

    with pytest.raises(ValueError, match=message):
        make_reader().read(path)

@pytest.mark.parametrize("path", sorted(INSTANCES_DIR.glob("*/*.sm")), ids=lambda path: path.name)
def test_read_parses_psplib_instances(path: Path) -> None:
    instance = InstanceReader(BestKnownSolutions.from_directory(LOWER_BOUNDS_DIR)).read(path)
    num_tasks = len(instance.durations)

    assert instance.resources.shape == (num_tasks, len(instance.available_resources))
    assert instance.successors_offsets[-1] == len(instance.successors) == len(instance.predecessors) == len(instance.predecessors_tasks)
    assert neighbors(instance.predecessors, instance.predecessors_offsets, 0) == []
    assert neighbors(instance.successors, instance.successors_offsets, num_tasks - 1) == []
    assert np.all(instance.resources <= instance.available_resources)
    assert instance.best_known_makespan > 0
