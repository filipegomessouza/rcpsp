"""Runs the BRKGA once with the configuration given by irace and prints its cost: the gap to the best known makespan.

irace calls it as: <configuration_id> <instance_id> <seed> <instance_path> --population_size ... --elite_fraction ...
"""
import os

os.environ["NUMBA_NUM_THREADS"] = "1"  # irace already runs several configurations in parallel

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # allows importing src when run outside the project root

import numpy as np
from src.BestKnownSolutions import BestKnownSolutions
from src.Brkga import Brkga
from src.ForwardBackwardDecoder import ForwardBackwardDecoder
from src.InstanceReader import InstanceReader

# Evaluation budget (number of schedules generated) of each run, by instance group (the folder of the instance file)
NUM_EVALUATIONS_BY_GROUP = {
    "j30": 1_000,
    "j60": 50_000,
    "j120": 50_000,
}

def parse_configuration(parameters: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--population_size", type=int, required=True)
    parser.add_argument("--elite_fraction", type=float, required=True)
    parser.add_argument("--mutant_fraction", type=float, required=True)
    parser.add_argument("--elite_inheritance_probability", type=float, required=True)

    return parser.parse_args(parameters)

def num_evaluations(instance_path: str) -> int:
    group = Path(instance_path).parent.name

    if group not in NUM_EVALUATIONS_BY_GROUP:
        raise ValueError(f"No evaluation budget for instance group '{group}' ({instance_path}).")

    return NUM_EVALUATIONS_BY_GROUP[group]

def main(arguments: list[str]) -> None:
    _configuration_id, _instance_id, seed, instance_path, *parameters = arguments
    configuration = parse_configuration(parameters)

    instance = InstanceReader(BestKnownSolutions.from_directory(ROOT / "lower_bounds")).read(instance_path)
    brkga = Brkga(
        decoder=ForwardBackwardDecoder(),
        population_size=configuration.population_size,
        elite_fraction=configuration.elite_fraction,
        mutant_fraction=configuration.mutant_fraction,
        elite_inheritance_probability=configuration.elite_inheritance_probability,
        num_evaluations=num_evaluations(instance_path),
        target_gap=0,  # a run that reaches the best known makespan cannot improve its cost, so it stops there
    )

    _, makespan = brkga.run(instance, np.random.default_rng(int(seed)))

    print((makespan - instance.best_known_makespan) / instance.best_known_makespan)

if __name__ == "__main__":
    main(sys.argv[1:])
