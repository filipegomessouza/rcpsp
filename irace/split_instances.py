"""Splits the instances of each group into a training set (60%) and a test set, with a fixed seed.

Writes irace/<group>/instances-train.txt and irace/<group>/instances-test.txt. Run it again after adding instances.
"""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GROUPS = ["j30", "j60", "j120"]
TRAIN_FRACTION = 0.6
SEED = 42

def write_names(path: Path, names: list[str]) -> None:
    path.write_text("".join(f"{name}\n" for name in names))

for group in GROUPS:
    names = sorted(path.name for path in (ROOT / "instances" / group).glob("*.sm"))
    num_train = int(len(names) * TRAIN_FRACTION + 0.5)  # rounds half up
    shuffled = list(np.random.default_rng(SEED).permutation(names))

    output_directory = ROOT / "irace" / group
    output_directory.mkdir(parents=True, exist_ok=True)
    write_names(output_directory / "instances-train.txt", sorted(shuffled[:num_train]))
    write_names(output_directory / "instances-test.txt", sorted(shuffled[num_train:]))

    print(f"{group}: {num_train} train, {len(names) - num_train} test")
