import numpy as np
from src.Decoder import Decoder
from src.Brkga import Brkga
from src.BestKnownSolutions import BestKnownSolutions
from src.InstanceReader import InstanceReader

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

instance = InstanceReader(BestKnownSolutions.from_directory("lower_bounds")).read("instances/j30/j301_1.sm")
_, fitness = brkga.run(instance, np.random.default_rng(42))

print(fitness, instance.best_known_makespan)
