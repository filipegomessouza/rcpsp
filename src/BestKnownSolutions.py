import json
from pathlib import Path
from typing import NamedTuple

class BestKnownSolution(NamedTuple):
    makespan: int           # upper bound; equals the optimal makespan when is_proven_optimal
    is_proven_optimal: bool

class BestKnownSolutions:
    """Best known makespans of PSPLIB instances, indexed by instance name (e.g. 'j301_1')."""

    def __init__(self, solutions: dict[str, BestKnownSolution]):
        self._solutions = solutions

    @classmethod
    def from_directory(cls, directory: str | Path) -> "BestKnownSolutions":
        """Reads every *_sm_merged.json file in the directory."""
        paths = sorted(Path(directory).glob("*_sm_merged.json"))

        if not paths:
            raise ValueError(f"No *_sm_merged.json files found in '{directory}'.")

        solutions = {}

        for path in paths:
            data = json.loads(path.read_text())

            for item in data["solutions"]:
                name = f"{data['instance_set']}{item['parameter']}_{item['instance']}"

                if name in solutions:
                    raise ValueError(f"Instance '{name}' appears more than once in '{directory}'.")

                solutions[name] = BestKnownSolution(makespan=item["upper_bound"], is_proven_optimal=item["is_proven_optimal"])

        return cls(solutions)

    def get(self, name: str) -> BestKnownSolution:
        if name not in self._solutions:
            raise ValueError(f"No best known solution for instance '{name}'.")

        return self._solutions[name]
