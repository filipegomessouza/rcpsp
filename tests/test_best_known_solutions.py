import json
from pathlib import Path
import pytest
from src.BestKnownSolution import BestKnownSolution
from src.BestKnownSolutions import BestKnownSolutions

LOWER_BOUNDS_DIR = Path(__file__).parent.parent / "lower_bounds"

def write_solutions(directory: Path, instance_set: str, solutions: list[dict]) -> None:
    path = directory / f"{instance_set}_sm_merged.json"
    path.write_text(json.dumps({"instance_set": instance_set, "solutions": solutions}))

def solution(parameter: int, instance: int, upper_bound: int, is_proven_optimal: bool) -> dict:
    return {"parameter": parameter, "instance": instance, "upper_bound": upper_bound, "is_proven_optimal": is_proven_optimal}

def test_from_directory_indexes_by_instance_name(tmp_path: Path) -> None:
    write_solutions(tmp_path, "j30", [solution(1, 2, 47, True)])
    write_solutions(tmp_path, "j120", [solution(1, 1, 105, False)])

    solutions = BestKnownSolutions.from_directory(tmp_path)

    assert solutions.get("j301_2") == BestKnownSolution(makespan=47, is_proven_optimal=True)
    assert solutions.get("j1201_1") == BestKnownSolution(makespan=105, is_proven_optimal=False)

def test_get_rejects_unknown_instance() -> None:
    with pytest.raises(ValueError, match="j301_1"):
        BestKnownSolutions({}).get("j301_1")

def test_from_directory_rejects_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="No \\*_sm_merged.json"):
        BestKnownSolutions.from_directory(tmp_path)

def test_from_directory_rejects_duplicated_instance(tmp_path: Path) -> None:
    write_solutions(tmp_path, "j30", [solution(1, 1, 43, True), solution(1, 1, 44, True)])

    with pytest.raises(ValueError, match="more than once"):
        BestKnownSolutions.from_directory(tmp_path)

def test_from_directory_reads_psplib_solutions() -> None:
    solutions = BestKnownSolutions.from_directory(LOWER_BOUNDS_DIR)

    assert solutions.get("j301_1") == BestKnownSolution(makespan=43, is_proven_optimal=True)
    assert solutions.get("j1201_1") == BestKnownSolution(makespan=105, is_proven_optimal=False)
