from pathlib import Path
from src.Analysis import Analysis

DECODERS = {
    "FBI": Path("results/fbi"),
    "FBI + SGS + ENCODING": Path("results/fbi_chromosome_adjustment"),
    "SGS": Path("results/sgs"),
}

INSTANCE_DIRECTORIES = [
    Path("instances/j30"),
    Path("instances/j60"),
    Path("instances/j120"),
]

INSTANCES_FILE = Path("experiments.txt")
OUTPUT_DIRECTORY = Path("results/ttt")

selected_paths = [Path(line) for line in INSTANCES_FILE.read_text().split()]

analysis = Analysis()

for directory in INSTANCE_DIRECTORIES:
    history_paths = {label: folder / f"{directory.name}_history_ttt.csv" for label, folder in DECODERS.items()}
    instances = [path for path in selected_paths if path.parent == directory]

    for instance in instances:
        target_makespan = analysis.best_known_makespan(history_paths, instance.stem)
        output_path = OUTPUT_DIRECTORY / f"{instance.stem}.png"
        analysis.ttt_plot(history_paths, instance.stem, target_makespan, output_path)
        print(f"Saved {output_path}")
