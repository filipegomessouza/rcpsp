from pathlib import Path
from src.Analysis import Analysis
from src.BestKnownSolutions import BestKnownSolutions
from src.Brkga import Brkga
from src.experiment_settings import DECODERS, num_evaluations, population_size
from src.Instance import Instance
from src.InstanceReader import InstanceReader
from src.Runner import Runner

INSTANCE_DIRECTORIES = [
    Path("instances/j30"),
    Path("instances/j60"),
    Path("instances/j120"),
    # Path("instances/test_j30"),
    # Path("instances/test_j60"),
    # Path("instances/test_j120"),
]

INSTANCES_FILE = Path("experiments.txt")  # only the instances listed here are run
RESULTS_DIRECTORY = Path("results")       # the results of each decoder go to results/<decoder name>/

def directory_population_size(instances: list[Instance], directory: Path) -> int:
    """Population size shared by the instances of the directory, which must all have the same number of activities."""
    sizes = {population_size(instance) for instance in instances}

    if len(sizes) != 1:
        raise ValueError(f"The instances of {directory} must all have the same number of activities, but give population sizes {sorted(sizes)}.")

    return sizes.pop()

decoders = {decoder_name: decoder_class() for decoder_name, decoder_class in DECODERS.items()}
reader = InstanceReader(BestKnownSolutions.from_directory("lower_bounds"))
analysis = Analysis()
selected_paths = [Path(line) for line in INSTANCES_FILE.read_text().split()]

for directory in INSTANCE_DIRECTORIES:
    instances = [reader.read(path) for path in sorted(path for path in selected_paths if path.parent == directory)]
    population = directory_population_size(instances, directory)
    evaluations = num_evaluations(directory.name)  # the same budget used by irace

    for decoder_name, decoder in decoders.items():
        brkga = Brkga(
            decoder=decoder,
            population_size=population,
            elite_fraction=0.1,
            mutant_fraction=0.18,
            elite_inheritance_probability=0.83,
            num_generations=None,
            num_generations_without_improvement=None,
            time_limit_seconds=None,
            num_evaluations=evaluations,
        )

        # Every decoder starts from the same base seed, so the runs of the decoders are paired
        runner = Runner(brkga, num_runs=200, base_seed=42)

        runs_path = RESULTS_DIRECTORY / decoder_name / f"{directory.name}.csv"
        summary_path = RESULTS_DIRECTORY / decoder_name / f"{directory.name}_summary.csv"
        history_path = RESULTS_DIRECTORY / decoder_name / f"{directory.name}_history.csv"

        print(f"Decoder {decoder_name}, population size {population}, {evaluations} evaluations")
        runner.run(instances, runs_path, history_path)

        print(analysis.grouped_results(runs_path, summary_path))
