from pathlib import Path
from src.Analysis import Analysis
from src.BestKnownSolutions import BestKnownSolutions
from src.Brkga import Brkga
from src.Decoder import Decoder
from src.InstanceReader import InstanceReader
from src.Runner import Runner

RUNS_PATH = "results/j30.csv"
SUMMARY_PATH = "results/j30_summary.csv"

brkga = Brkga(
    decoder=Decoder(),
    population_size=100,
    elite_fraction=0.2,
    mutant_fraction=0.1,
    elite_inheritance_probability=0.7,
    num_generations=1000,
    num_generations_without_improvement=100,
    time_limit_seconds=60.0
)

reader = InstanceReader(BestKnownSolutions.from_directory("lower_bounds"))
instances = [reader.read(path) for path in sorted(Path("instances/j30").glob("*.sm"))]

Runner(brkga, num_runs=5, base_seed=42).run(instances, RUNS_PATH)

print(Analysis().grouped_results(RUNS_PATH, SUMMARY_PATH))
