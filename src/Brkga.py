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

        self._num_generations = num_generations
        self._num_generations_without_improvement = num_generations_without_improvement
        self._time_limit_seconds = time_limit_seconds

        validator = Validator()
        self._validate_parameters(validator)

        self._num_elite = int(self._elite_fraction * self._population_size)
        self._num_non_elite = self._population_size - self._num_elite
        self._num_mutants = int(self._mutant_fraction * self._population_size)

        self._validate_population_partition(validator)

    def _validate_parameters(self, validator: Validator) -> None:
        validator.validate_positive_integer(self._chromosome_size, "chromosome_size")
        validator.validate_positive_integer(self._population_size, "population_size")
        validator.validate_percentage(self._elite_fraction, "elite_fraction")
        validator.validate_percentage(self._mutant_fraction, "mutant_fraction")
        validator.validate_percentage(self._elite_inheritance_probability, "elite_inheritance_probability")
        validator.validate_sum_less_than_or_equal(self._elite_fraction, self._mutant_fraction, "elite_fraction", "mutant_fraction", 1.0)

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

    def _validate_population_partition(self, validator: Validator) -> None:
        validator.validate_positive_integer(self._num_elite, "num_elite")
        validator.validate_positive_integer(self._num_non_elite, "num_non_elite")

    def _evaluate(self, population: Population) -> tuple[Population, Fitness]:
        decoded = [self._decoder.decode(chromosome) for chromosome in population]
        decoded_population = np.array([chromosome for chromosome, _ in decoded])
        population_fitness = np.array([fitness for _, fitness in decoded])

        return decoded_population, population_fitness

    def _sort_population_indexes(self, population_fitness: Fitness) -> Indexes:
        return np.argsort(population_fitness)

    def run(self, rng: Rng) -> tuple[Chromosome, int]:
        started_at = time.perf_counter()
        current_generation = 0
        generations_without_improvement = 0

        population_chromosomes, population_fitness = self._evaluate(self._generate_initial_population(rng))
        population_indexes = self._sort_population_indexes(population_fitness)

        best_fitness = population_fitness[population_indexes[0]]

        while not self._stop_condition_is_met(current_generation, started_at, generations_without_improvement):
            population_chromosomes, population_fitness = self._next_generation(population_chromosomes, population_fitness, population_indexes, rng)
            population_indexes = self._sort_population_indexes(population_fitness)

            current_generation += 1

            if population_fitness[population_indexes[0]] < best_fitness:
                best_fitness = population_fitness[population_indexes[0]]
                generations_without_improvement = 0
            else:
                generations_without_improvement += 1

        best_index = population_indexes[0]

        return population_chromosomes[best_index], int(population_fitness[best_index])

    def _next_generation(self, population_chromosomes: Population, population_fitness: Fitness, population_indexes: Indexes, rng: Rng) -> tuple[Population, Fitness]:
        elite_indexes = population_indexes[:self._num_elite]
        elite_chromosomes = population_chromosomes[elite_indexes]
        elite_fitness = population_fitness[elite_indexes]

        mutants = self._generate_mutants(rng)

        elite_parent_ranks, non_elite_parent_ranks = self._selection(self._num_non_elite - self._num_mutants, rng)
        elite_parents = population_chromosomes[population_indexes[elite_parent_ranks]]
        non_elite_parents = population_chromosomes[population_indexes[non_elite_parent_ranks]]
        offspring = self._crossover(elite_parents, non_elite_parents, rng)

        new_chromosomes, new_fitness = self._evaluate(np.concatenate([mutants, offspring]))

        return np.concatenate([elite_chromosomes, new_chromosomes]), np.concatenate([elite_fitness, new_fitness])

    def _stop_condition_is_met(self, current_generation: int, started_at: float, generations_without_improvement: int) -> bool:
        return (
            (self._num_generations is not None and current_generation >= self._num_generations) or
            (self._time_limit_seconds is not None and (time.perf_counter() - started_at) >= self._time_limit_seconds) or
            (self._num_generations_without_improvement is not None and generations_without_improvement >= self._num_generations_without_improvement)
        )

    def _selection(self, num_pairs: int, rng: Rng) -> tuple[Indexes, Indexes]:
        elite_parent_ranks = rng.integers(0, self._num_elite, num_pairs)
        non_elite_parent_ranks = rng.integers(self._num_elite, self._population_size, num_pairs)

        return elite_parent_ranks, non_elite_parent_ranks

    def _crossover(self, elite_parents: Population, non_elite_parents: Population, rng: Rng) -> Population:
        mask = rng.random(elite_parents.shape) < self._elite_inheritance_probability

        return np.where(mask, elite_parents, non_elite_parents)

    def _generate_initial_population(self, rng: Rng) -> Population:
        return self._generate_random_chromosomes(self._population_size, rng)

    def _generate_mutants(self, rng: Rng) -> Population:
        return self._generate_random_chromosomes(self._num_mutants, rng)

    def _generate_random_chromosomes(self, size: int, rng: Rng) -> Population:
        return rng.random((size, self._chromosome_size))
