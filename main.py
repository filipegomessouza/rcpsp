from pathlib import Path
from src.Analysis import Analysis
from src.BestKnownSolutions import BestKnownSolutions
from src.Brkga import Brkga
from src.ChromosomeAdjustmentDecoder import ChromosomeAdjustmentDecoder
from src.Decoder import Decoder
from src.ForwardBackwardDecoder import ForwardBackwardDecoder
from src.Instance import Instance
from src.InstanceReader import InstanceReader
from src.Runner import Runner

INSTANCE_DIRECTORIES = [
    Path("instances/j30"),
    Path("instances/j60"),
    Path("instances/j120"),
    # Path("instances/test"),
]

DECODERS = {
    "sgs": Decoder(),
    "fbi": ForwardBackwardDecoder(),
    "fbi_chromosome_adjustment": ChromosomeAdjustmentDecoder(),
}

INSTANCES_FILE = Path("experiments.txt")  # only the instances listed here are run
RESULTS_DIRECTORY = Path("results")
POPULATION_SIZE_PER_ACTIVITY = 10

def num_activities(instances: list[Instance], directory: Path) -> int:
    """Number of activities (without the source and the sink), which must be the same for every instance of the directory."""
    sizes = {len(instance.durations) - 2 for instance in instances}

    if len(sizes) != 1:
        raise ValueError(f"The instances of {directory} must all have the same number of activities, but have {sorted(sizes)}.")

    return sizes.pop()

reader = InstanceReader(BestKnownSolutions.from_directory("lower_bounds"))
analysis = Analysis()
selected_paths = [Path(line) for line in INSTANCES_FILE.read_text().split()]

for directory in INSTANCE_DIRECTORIES:
    instances = [reader.read(path) for path in sorted(path for path in selected_paths if path.parent == directory)]
    population_size = POPULATION_SIZE_PER_ACTIVITY * num_activities(instances, directory)

    for decoder_name, decoder in DECODERS.items():
        brkga = Brkga(
            decoder=decoder,
            population_size=population_size,
            elite_fraction=0.2,
            mutant_fraction=0.1,
            elite_inheritance_probability=0.7,
            num_generations=None,
            num_generations_without_improvement=None,
            time_limit_seconds=None,
            num_evaluations=50000
        )

        runner = Runner(brkga, num_runs=5, base_seed=42)

        runs_path = RESULTS_DIRECTORY / decoder_name / f"{directory.name}.csv"
        summary_path = RESULTS_DIRECTORY / decoder_name / f"{directory.name}_summary.csv"
        history_path = RESULTS_DIRECTORY / decoder_name / f"{directory.name}_history.csv"

        print(f"Decoder {decoder_name}, population size {population_size}")
        runner.run(instances, runs_path, history_path)

        print(analysis.grouped_results(runs_path, summary_path))
