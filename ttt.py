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
    # Path("instances/test_j30"),
    # Path("instances/test_j60"),
    # Path("instances/test_j120"),
]

INSTANCES_FILE = Path("experiments_2.txt")
OUTPUT_DIRECTORY = Path("results/ttt")

# target = best known makespan + offset; each relaxed target (BKS + 1, BKS + 2) gets its own file
TARGET_OFFSETS = {0: "", 1: "_relaxed", 2: "_relaxed2"}

selected_paths = [Path(line) for line in INSTANCES_FILE.read_text().split()]

analysis = Analysis()

for directory in INSTANCE_DIRECTORIES:
    history_paths = {label: folder / f"{directory.name}_history_ttt.csv" for label, folder in DECODERS.items()}
    instances = [path for path in selected_paths if path.parent == directory]

    for instance in instances:
        best_known_makespan = analysis.best_known_makespan(history_paths, instance.stem)

        for offset, suffix in TARGET_OFFSETS.items():
            output_path = OUTPUT_DIRECTORY / f"{instance.stem}{suffix}.eps"
            analysis.ttt_plot(history_paths, instance.stem, best_known_makespan + offset, output_path)
            print(f"Saved {output_path}")
