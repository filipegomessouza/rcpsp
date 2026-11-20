from pathlib import Path
from src.Analysis import Analysis

HISTORY_PATHS = [
    Path("results/fbi/j30_history.csv"),
    Path("results/fbi/j60_history.csv"),
    Path("results/fbi/j120_history.csv"),

    Path("results/fbi_chromosome_adjustment/j30_history.csv"),
    Path("results/fbi_chromosome_adjustment/j60_history.csv"),
    Path("results/fbi_chromosome_adjustment/j120_history.csv"),

    Path("results/sgs/j30_history.csv"),
    Path("results/sgs/j60_history.csv"),
    Path("results/sgs/j120_history.csv"),
]

INSTANCE_DIRECTORIES = [
    Path("instances/j30"),
    Path("instances/j60"),
    Path("instances/j120"),
]

INSTANCES_FILE = Path("experiments.txt")

selected_paths = [Path(line) for line in INSTANCES_FILE.read_text().split()]

analysis = Analysis()

for directory in INSTANCE_DIRECTORIES:
    instances = [path for path in selected_paths if path.parent == directory]

    for instance in instances:
        print(f"Instance {instance.name}")
        for history_path in HISTORY_PATHS:
            if history_path.name.startswith(directory.name):
                output_path = Path("results/convergence") / history_path.parent.name / f"{directory.name}_{instance.name}.png"
                output_path.parent.mkdir(parents=True, exist_ok=True)
                analysis.convergence_plot(history_path, instance.name.split('.')[0], 1, output_path)
                print(f"Saved {output_path}")
