"""Splits the instances of each group into a training set (60%) and a test set, with a fixed seed.

The instances run by main.py (listed in experiments.txt) are left out of both sets, so that the final results are not biased
by the tuning. The split is stratified by PSPLIB parameter group (the 13 in j3013_4.sm): 60% of the instances of each parameter
group go to training.

Writes irace/<group>/instances-train.txt and irace/<group>/instances-test.txt. Run it again after adding instances.
"""
import re
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GROUPS = ["j30", "j60", "j120"]
EXCLUDED_INSTANCES_FILE = ROOT / "experiments.txt"
TRAIN_FRACTION = 0.6
SEED = 42

def write_names(path: Path, names: list[str]) -> None:
    path.write_text("".join(f"{name}\n" for name in names))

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
    write_names(output_directory / "instances-train.txt", sorted(train))
    write_names(output_directory / "instances-test.txt", sorted(test))

    print(f"{group}: {len(train)} train, {len(test)} test")
