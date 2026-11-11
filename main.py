from pathlib import Path
from src.Analysis import Analysis
from src.BestKnownSolutions import BestKnownSolutions
from src.Brkga import Brkga
from src.ForwardBackwardDecoder import ForwardBackwardDecoder
from src.InstanceReader import InstanceReader
from src.Runner import Runner

INSTANCE_DIRECTORIES = [
    Path("instances/j30"),
    Path("instances/j60"),
    Path("instances/j120"),
    # Path("instances/test"),
]

INSTANCES_FILE = Path("experiments.txt")  # only the instances listed here are run
RESULTS_DIRECTORY = Path("results")

brkga = Brkga(
    decoder=ForwardBackwardDecoder(),
    population_size=123,
    elite_fraction=0.1296,
    mutant_fraction=0.1244,
    elite_inheritance_probability=0.6566,
    num_generations=None,
    num_generations_without_improvement=None,
    time_limit_seconds=None,
    num_evaluations=5000
)

reader = InstanceReader(BestKnownSolutions.from_directory("lower_bounds"))
runner = Runner(brkga, num_runs=5, base_seed=42)
analysis = Analysis()
selected_paths = [Path(line) for line in INSTANCES_FILE.read_text().split()]

for directory in INSTANCE_DIRECTORIES:
    runs_path = RESULTS_DIRECTORY / f"{directory.name}.csv"
    summary_path = RESULTS_DIRECTORY / f"{directory.name}_summary.csv"
    history_path = RESULTS_DIRECTORY / f"{directory.name}_history.csv"

    instances = [reader.read(path) for path in sorted(path for path in selected_paths if path.parent == directory)]
    runner.run(instances, runs_path, history_path)

    print(analysis.grouped_results(runs_path, summary_path))
