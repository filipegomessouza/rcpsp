import time
import numpy as np
from typing import Optional
from src.BaseDecoder import BaseDecoder
from src.Validator import Validator
from src.types import Chromosome, Fitness, Indexes, Population, Rng

class Brkga:
    def __init__(
        self,
        decoder: BaseDecoder,
        chromosome_size: int,
        population_size: int,
        elite_fraction: float,
        mutant_fraction: float,
        elite_inheritance_probability: float,
        num_generations: Optional[int] = None,
        num_generations_without_improvement: Optional[int] = None,
        time_limit_seconds: Optional[float] = None,
    ):
        self._decoder = decoder
        self._chromosome_size = chromosome_size
        self._population_size = population_size
        self._elite_fraction = elite_fraction
        self._mutant_fraction = mutant_fraction
        self._elite_inheritance_probability = elite_inheritance_probability

        self._num_elite = int(self._elite_fraction * self._population_size)
        self._num_non_elite = self._population_size - self._num_elite
        self._num_mutants = int(self._mutant_fraction * self._population_size)

        self._num_generations = num_generations
        self._num_generations_without_improvement = num_generations_without_improvement
        self._time_limit_seconds = time_limit_seconds

        self._validate_parameters()

    def _validate_parameters(self):
        validator = Validator()
        validator.validate_positive_integer(self._chromosome_size, "chromosome_size")
        validator.validate_positive_integer(self._population_size, "population_size")
        validator.validate_percentage(self._elite_fraction, "elite_fraction")
        validator.validate_percentage(self._mutant_fraction, "mutant_fraction")
        validator.validate_percentage(self._elite_inheritance_probability, "elite_inheritance_probability")
        validator.validate_sum_less_than_or_equal(self._elite_fraction, self._mutant_fraction, "elite_fraction", "mutant_fraction", 1.0)
        validator.validate_positive_integer(int(self._elite_fraction * self._population_size), "num_elite")
        validator.validate_positive_integer(self._population_size - int(self._elite_fraction * self._population_size), "num_non_elite")

        validator.validate_at_least_one_defined({
            "num_generations": self._num_generations,
            "num_generations_without_improvement": self._num_generations_without_improvement,
            "time_limit_seconds": self._time_limit_seconds,
        })

        if self._num_generations is not None:
            validator.validate_positive_integer(self._num_generations, "num_generations")

        if self._num_generations_without_improvement is not None:
            validator.validate_positive_integer(self._num_generations_without_improvement, "num_generations_without_improvement")

        if self._time_limit_seconds is not None:
            validator.validate_positive_number(self._time_limit_seconds, "time_limit_seconds")

    def _evaluate(self, population: Population) -> tuple[Population, Fitness]:
        decoded = [self._decoder.decode(chromosome) for chromosome in population]
        decoded_population = np.array([chromosome for chromosome, _ in decoded])
        population_fitness = np.array([fitness for _, fitness in decoded])

        return decoded_population, population_fitness

    def _sort_population_indexes_by_fitness(self, population_indexes: Indexes, population_fitness: Fitness) -> Indexes:
        return population_indexes[np.argsort(population_fitness)]

    def run(self, rng: Rng) -> int:
        started_at = time.perf_counter()
        current_generation = 0
        generations_without_improvement = 0

        population_indexes = np.arange(self._population_size)
        population_chromosomes, population_fitness = self._evaluate(self._generate_initial_population(rng))
        population_indexes = self._sort_population_indexes_by_fitness(population_indexes, population_fitness)

        best_fitness = population_fitness[population_indexes[0]]

        while not self._stop_condition_is_met(current_generation, started_at, generations_without_improvement):
            next_population_chromosomes = self._generate_mutants(rng) + population_chromosomes[population_indexes[:self._num_elite]]

            for _ in range(self._num_non_elite - self._num_mutants):
                elite_parent_index, non_elite_parent_index = self._selection(rng)
                offspring = self._crossover(elite_parent_index, non_elite_parent_index, population_chromosomes, population_indexes, rng)
                next_population_chromosomes = np.concatenate([next_population_chromosomes, offspring])

            population_chromosomes, population_fitness = self._evaluate(next_population_chromosomes)
            population_indexes = self._sort_population_indexes_by_fitness(population_indexes, population_fitness)

            current_generation += 1

            if population_fitness[population_indexes[0]] < best_fitness:
                best_fitness = population_fitness[population_indexes[0]]
                generations_without_improvement = 0
            else:
                generations_without_improvement += 1

        return 0

    def _stop_condition_is_met(self, current_generation: int, started_at: float, generations_without_improvement: int) -> bool:
        return (
            (self._num_generations is not None and current_generation >= self._num_generations) or
            (self._time_limit_seconds is not None and (time.perf_counter() - started_at) >= self._time_limit_seconds) or
            (self._num_generations_without_improvement is not None and generations_without_improvement >= self._num_generations_without_improvement)
        )

    def _selection(self, rng: Rng) -> tuple[int, int]:
        elite_parent_index = rng.integers(0, self._num_elite)
        non_elite_parent_index = rng.integers(self._num_elite, self._population_size)

        return int(elite_parent_index), int(non_elite_parent_index)

    def _crossover(self, index_parent_1: int, index_parent_2: int, population_chromosomes: Population, population_indexes: Indexes, rng: Rng) -> Chromosome:
        parent1 = population_chromosomes[population_indexes[index_parent_1]]
        parent2 = population_chromosomes[population_indexes[index_parent_2]]
        mask = rng.random(parent1.shape) < self._elite_inheritance_probability

        return np.where(mask, parent1, parent2)

    def _generate_initial_population(self, rng: Rng) -> Population:
        return self._generate_random_chromosomes(self._population_size, rng)

    def _generate_mutants(self, rng: Rng) -> Population:
        return self._generate_random_chromosomes(self._num_mutants, rng)

    def _generate_random_chromosomes(self, size: int, rng: Rng) -> Population:
        return rng.random((size, self._chromosome_size))
