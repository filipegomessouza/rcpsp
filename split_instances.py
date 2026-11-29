"""Splits the PSPLIB instances into a small training set and a test set for a single tuning of j30, j60 and j120, stratified by
parameter group, with a fixed seed.

The three classes are tuned together, so that main.py runs a single configuration on all of them: the tuned parameters are
fractions and a probability, which do not depend on the instance size (the population size, which does, is not tuned), and
the cost is the relative gap, compared by rank on each instance.

The instances run by main.py (listed in experiments.txt) are left out of both sets, so that the final results are not biased
by the tuning. The final instances are a sample of the same PSPLIB classes, so the training and test sets are drawn from all
the parameter groups of each class (the 13 in j3013_4.sm): INSTANCES_PER_GROUP instances of each group go to training and as
many to the test set (fewer when the final instances leave too few in the group). The groups with resource strength 1.0
(j30 and j60 groups 4, 8, ..., 48) are left out: their optimal makespan is the critical path length, so every configuration
ties on them and they only spend the tuning budget.

The three decoders are tuned together: each instance is written once per decoder, as '<class>/<instance> --decoder <name>',
and the lines of the same instance are consecutive. The training instances of all classes are shuffled together (keeping the
lines of each instance together), since the scenario uses them in the given order with eachTest = number of decoders, so that
every elimination test sees all the decoders of the same instances, and the races mix instance sizes from the start.

Writes irace/instances-train.txt and irace/instances-test.txt, and the lines of each decoder in
irace/instances-{train,test}-<decoder>.txt for the separate tuning of each decoder. Run it again after adding instances.
"""
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from src.experiment_settings import DECODERS

ROOT = Path(__file__).resolve().parent

CLASSES = ["j30", "j60", "j120"]
EXCLUDED_INSTANCES_FILE = ROOT / "experiments.txt"
OUTPUT_DIRECTORY = ROOT / "irace"
INSTANCES_PER_GROUP = 2
## Parameter groups with resource strength 1.0 (the resource strength varies fastest, over 4 levels in j30 and j60, and is at
## most 0.5 in j120)
TRIVIAL_PARAMETER_GROUPS = {"j30": set(range(4, 49, 4)), "j60": set(range(4, 49, 4)), "j120": set()}
SEED = 42

def write_instances(path: Path, names: list[str]) -> None:
    path.write_text("".join(f"{name} --decoder {decoder_name}\n" for name in names for decoder_name in DECODERS))

def names_by_parameter_group(instance_class: str, excluded: set[str]) -> dict[int, list[str]]:
    """Returns the instances of the class that are not excluded, as '<class>/<instance>', by parameter group."""
    names_by_parameter = defaultdict(list)

    for path in sorted((ROOT / "instances" / instance_class).glob("*.sm")):
        if path.name in excluded:
            continue

        match = re.fullmatch(rf"{instance_class}(\d+)_\d+\.sm", path.name)

        if match is None:
            raise ValueError(f"Instance '{path.name}' does not follow the PSPLIB name pattern.")

        names_by_parameter[int(match.group(1))].append(f"{instance_class}/{path.name}")

    return names_by_parameter

excluded = {Path(line).name for line in EXCLUDED_INSTANCES_FILE.read_text().split()}
rng = np.random.default_rng(SEED)
train, test = [], []

for instance_class in CLASSES:
    num_train_before, num_test_before = len(train), len(test)

    for parameter_group, names in sorted(names_by_parameter_group(instance_class, excluded).items()):
        if parameter_group in TRIVIAL_PARAMETER_GROUPS[instance_class]:
            continue

        num_train = min(INSTANCES_PER_GROUP, (len(names) + 1) // 2)  # training gets the extra instance of an odd remainder
        shuffled = list(rng.permutation(names))

        train += shuffled[:num_train]
        test += shuffled[num_train:num_train + INSTANCES_PER_GROUP]

    print(f"{instance_class}: {len(train) - num_train_before} train, {len(test) - num_test_before} test")

OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
write_instances(OUTPUT_DIRECTORY / "instances-train.txt", list(rng.permutation(sorted(train))))
write_instances(OUTPUT_DIRECTORY / "instances-test.txt", sorted(test))

## The separate tuning of each decoder (see irace/scenario-<decoder>.txt) uses the same instances, in the same order
for decoder_name in DECODERS:
    for set_name in ["train", "test"]:
        lines = (OUTPUT_DIRECTORY / f"instances-{set_name}.txt").read_text().splitlines(keepends=True)
        (OUTPUT_DIRECTORY / f"instances-{set_name}-{decoder_name}.txt").write_text(
            "".join(line for line in lines if line.split()[-1] == decoder_name))

print(f"total: {len(train)} train, {len(test)} test, {len(DECODERS)} decoders each")
