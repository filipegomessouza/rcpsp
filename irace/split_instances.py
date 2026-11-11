"""Splits the instances of each group into a training set (60%) and a test set, with a fixed seed.

The instances run by main.py (listed in experiments.txt) are left out of both sets, so that the final results are not biased
by the tuning. The split is stratified by PSPLIB parameter group (the 13 in j3013_4.sm): 60% of the instances of each parameter
group go to training.

The three decoders are tuned together: each instance is written once per decoder, as '<instance> --decoder <name>', and the
lines of the same instance are consecutive. The training instances are shuffled (keeping the lines of each instance together),
since the scenarios use them in the given order with eachTest = number of decoders, so that every elimination test sees all
the decoders of the same instances.

Writes irace/<group>/instances-train.txt and irace/<group>/instances-test.txt. Run it again after adding instances.
"""
import re
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # allows importing src when run outside the project root

from src.experiment_settings import DECODERS

GROUPS = ["j30", "j60", "j120"]
EXCLUDED_INSTANCES_FILE = ROOT / "experiments.txt"
TRAIN_FRACTION = 0.6
SEED = 42

def write_instances(path: Path, names: list[str]) -> None:
    path.write_text("".join(f"{name} --decoder {decoder_name}\n" for name in names for decoder_name in DECODERS))

def names_by_parameter_group(group: str, excluded: set[str]) -> dict[int, list[str]]:
    names_by_parameter = defaultdict(list)

    for path in sorted((ROOT / "instances" / group).glob("*.sm")):
        if path.name in excluded:
            continue

        match = re.fullmatch(rf"{group}(\d+)_\d+\.sm", path.name)

        if match is None:
            raise ValueError(f"Instance '{path.name}' does not follow the PSPLIB name pattern.")

        names_by_parameter[int(match.group(1))].append(path.name)

    return names_by_parameter

excluded = {Path(line).name for line in EXCLUDED_INSTANCES_FILE.read_text().split()}

for group in GROUPS:
    rng = np.random.default_rng(SEED)
    train, test = [], []

    for _, names in sorted(names_by_parameter_group(group, excluded).items()):
        num_train = int(len(names) * TRAIN_FRACTION + 0.5)  # rounds half up
        shuffled = list(rng.permutation(names))

        train += shuffled[:num_train]
        test += shuffled[num_train:]

    output_directory = ROOT / "irace" / group
    output_directory.mkdir(parents=True, exist_ok=True)
    write_instances(output_directory / "instances-train.txt", list(rng.permutation(sorted(train))))
    write_instances(output_directory / "instances-test.txt", sorted(test))

    print(f"{group}: {len(train)} train, {len(test)} test, {len(DECODERS)} decoders each")
