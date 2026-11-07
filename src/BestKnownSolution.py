from typing import NamedTuple

class BestKnownSolution(NamedTuple):
    makespan: int           # upper bound; equals the optimal makespan when is_proven_optimal
    is_proven_optimal: bool
