from pathlib import Path
from src.Analysis import Analysis

DECODERS = {
    "SSGS": Path("results/sgs"),
    "SSGS + FBI": Path("results/fbi"),
    "SSGS + FBI + Adj.": Path("results/fbi_chromosome_adjustment"),
}

INSTANCE_DIRECTORIES = [
    Path("instances/j30"),
    Path("instances/j60"),
    Path("instances/j120"),
]

INSTANCES_FILE = Path("experiments.txt")
OUTPUT_DIRECTORY = Path("results/convergence")

selected_paths = [Path(line) for line in INSTANCES_FILE.read_text().split()]

analysis = Analysis()

for directory in INSTANCE_DIRECTORIES:
    history_paths = {label: folder / f"{directory.name}_history.csv" for label, folder in DECODERS.items()}
    instances = [path for path in selected_paths if path.parent == directory]

    for instance in instances:
        output_path = OUTPUT_DIRECTORY / f"{instance.stem}.eps"
        analysis.convergence_plot(history_paths, instance.stem, 1, output_path)
        print(f"Saved {output_path}")
