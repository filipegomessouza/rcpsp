import time
import numpy as np
import pytest
from src.BaseDecoder import BaseDecoder
from src.Brkga import Brkga
from src.Instance import Instance
from src.types import Chromosome, Fitness, Population, Rng
from tests.helpers import make_instance

CHROMOSOME_SIZE = 10
POPULATION_SIZE = 50
ELITE_FRACTION = 0.2
MUTANT_FRACTION = 0.1
ELITE_INHERITANCE_PROBABILITY = 0.7

NUM_ELITE = 10
NUM_NON_ELITE = 40
NUM_MUTANTS = 5

class SortingDecoder(BaseDecoder):
    """Sorts the keys (to check the write-back) and uses their sum as fitness."""

    def __init__(self) -> None:
        self.calls = 0

    def decode(self, chromosome: Chromosome, instance: Instance) -> tuple[Chromosome, int]:
        self.calls += 1
        sorted_chromosome = np.sort(chromosome)

        return sorted_chromosome, int(sorted_chromosome.sum() * 1000)

class DecreasingDecoder(BaseDecoder):
    """Each decoded chromosome has a fitness one unit lower than the previous one."""

    def __init__(self) -> None:
        self.calls = 0

    def decode(self, chromosome: Chromosome, instance: Instance) -> tuple[Chromosome, int]:
        self.calls += 1

        return chromosome, 1000 - self.calls

class ConstantDecoder(BaseDecoder):
    """Always returns the same fitness, so the population never improves."""

    def __init__(self) -> None:
        self.calls = 0

    def decode(self, chromosome: Chromosome, instance: Instance) -> tuple[Chromosome, int]:
        self.calls += 1

        return chromosome, 42

INSTANCE = make_instance(CHROMOSOME_SIZE + 2)

def make_brkga(decoder: BaseDecoder | None = None, **kwargs: object) -> Brkga:
    params = {
        "decoder": decoder if decoder is not None else SortingDecoder(),
        "population_size": POPULATION_SIZE,
        "elite_fraction": ELITE_FRACTION,
        "mutant_fraction": MUTANT_FRACTION,
        "elite_inheritance_probability": ELITE_INHERITANCE_PROBABILITY,
    }
    params.update(kwargs)

    if not any(key in params for key in ("num_generations", "num_generations_without_improvement", "time_limit_seconds", "target_gap", "num_evaluations")):
        params["num_generations"] = 10

    return Brkga(**params)

@pytest.fixture
def rng() -> Rng:
    return np.random.default_rng(0)

# Parameter validation

def test_constructor_computes_population_partitions() -> None:
    brkga = make_brkga()

    assert brkga._num_elite == NUM_ELITE
    assert brkga._num_non_elite == NUM_NON_ELITE
    assert brkga._num_mutants == NUM_MUTANTS

@pytest.mark.parametrize("kwargs", [
    {"num_generations": 1},
    {"num_generations_without_improvement": 1},
    {"time_limit_seconds": 0.5},
    {"target_gap": 0},
    {"target_gap": 0.05},
    {"num_evaluations": POPULATION_SIZE},
    {"num_evaluations": np.int64(1000)},
    {"population_size": np.int64(10), "num_generations": np.int64(1)},
])
def test_constructor_accepts_valid_parameters(kwargs: dict[str, object]) -> None:
    make_brkga(**kwargs)

def test_constructor_requires_at_least_one_stop_condition() -> None:
    with pytest.raises(ValueError, match="num_generations, num_generations_without_improvement, time_limit_seconds, target_gap, num_evaluations"):
        Brkga(SortingDecoder(), POPULATION_SIZE, ELITE_FRACTION, MUTANT_FRACTION, ELITE_INHERITANCE_PROBABILITY)

@pytest.mark.parametrize("kwargs, field", [
    ({"elite_fraction": 0.05, "population_size": 10}, "num_elite"),
    ({"elite_fraction": 1.0, "mutant_fraction": 0.0}, "num_non_elite"),
    ({"elite_fraction": 0.6, "mutant_fraction": 0.5}, "elite_fraction and mutant_fraction"),
    ({"elite_inheritance_probability": 1.5}, "elite_inheritance_probability"),
    ({"time_limit_seconds": 0}, "time_limit_seconds"),
    ({"num_generations": 0}, "num_generations"),
    ({"num_generations_without_improvement": 0}, "num_generations_without_improvement"),
    ({"target_gap": -0.1}, "target_gap"),
    ({"num_evaluations": 0}, "num_evaluations"),
    ({"num_evaluations": POPULATION_SIZE - 1}, "num_evaluations must be greater than or equal to population_size"),
])
def test_constructor_rejects_invalid_parameters(kwargs: dict[str, object], field: str) -> None:
    with pytest.raises(ValueError, match=field):
        make_brkga(**kwargs)

# Chromosome generation

def test_chromosome_size_excludes_source_and_sink() -> None:
    assert make_brkga()._chromosome_size(make_instance(32)) == 30

def test_generate_random_chromosomes_returns_matrix_of_keys(rng: Rng) -> None:
    chromosomes = make_brkga()._generate_random_chromosomes(7, CHROMOSOME_SIZE, rng)

    assert chromosomes.shape == (7, CHROMOSOME_SIZE)
    assert np.all((chromosomes >= 0) & (chromosomes < 1))

def test_generate_initial_population_and_mutants_have_expected_sizes(rng: Rng) -> None:
    brkga = make_brkga()

    assert brkga._generate_initial_population(CHROMOSOME_SIZE, rng).shape == (POPULATION_SIZE, CHROMOSOME_SIZE)
    assert brkga._generate_mutants(CHROMOSOME_SIZE, rng).shape == (NUM_MUTANTS, CHROMOSOME_SIZE)

# Evaluation

def test_evaluate_replaces_chromosomes_with_decoded_ones(rng: Rng) -> None:
    brkga = make_brkga()
    population = brkga._generate_initial_population(CHROMOSOME_SIZE, rng)
    original = population.copy()

    decoded_population, fitness = brkga._evaluate(population, INSTANCE)

    assert np.array_equal(decoded_population, np.sort(original, axis=1))
    assert np.array_equal(fitness, (np.sort(original, axis=1).sum(axis=1) * 1000).astype(int))
    assert np.array_equal(population, original)

def test_evaluate_uses_decoder_decode_population(rng: Rng) -> None:
    class PopulationDecoder(ConstantDecoder):
        def decode_population(self, population: Population, instance: Instance) -> tuple[Population, Fitness]:
            self.population_calls += 1

            return population, np.full(len(population), 7, dtype=np.int64)

    decoder = PopulationDecoder()
    decoder.population_calls = 0
    brkga = make_brkga(decoder)

    _, fitness = brkga._evaluate(brkga._generate_initial_population(CHROMOSOME_SIZE, rng), INSTANCE)

    assert decoder.population_calls == 1
    assert decoder.calls == 0
    assert np.all(fitness == 7)

# Selection and crossover

def test_selection_returns_ranks_in_elite_and_non_elite_ranges(rng: Rng) -> None:
    elite_ranks, non_elite_ranks = make_brkga()._selection(1000, rng)

    assert elite_ranks.shape == non_elite_ranks.shape == (1000,)
    assert set(elite_ranks) == set(range(NUM_ELITE))
    assert set(non_elite_ranks) == set(range(NUM_ELITE, POPULATION_SIZE))

def test_selection_with_zero_pairs_returns_empty_arrays(rng: Rng) -> None:
    elite_ranks, non_elite_ranks = make_brkga()._selection(0, rng)

    assert elite_ranks.shape == non_elite_ranks.shape == (0,)

@pytest.mark.parametrize("probability, expected_parent", [(1.0, "elite"), (0.0, "non_elite")])
def test_crossover_with_extreme_probabilities_copies_one_parent(rng: Rng, probability: float, expected_parent: str) -> None:
    elite_parents = np.zeros((3, CHROMOSOME_SIZE))
    non_elite_parents = np.ones((3, CHROMOSOME_SIZE))
    brkga = make_brkga(elite_inheritance_probability=probability)

    offspring = brkga._crossover(elite_parents, non_elite_parents, rng)

    expected = elite_parents if expected_parent == "elite" else non_elite_parents
    assert np.array_equal(offspring, expected)

def test_crossover_inherits_from_elite_with_given_probability(rng: Rng) -> None:
    elite_parents = np.zeros((1000, CHROMOSOME_SIZE))
    non_elite_parents = np.ones((1000, CHROMOSOME_SIZE))

    offspring = make_brkga()._crossover(elite_parents, non_elite_parents, rng)

    elite_share = 1 - offspring.mean()
    assert elite_share == pytest.approx(ELITE_INHERITANCE_PROBABILITY, abs=0.02)

# Sorting

def test_sort_population_indexes_orders_by_ascending_fitness() -> None:
    fitness = np.array([5, 1, 3])

    assert list(make_brkga()._sort_population_indexes(fitness)) == [1, 2, 0]

# Next generation

def test_next_generation_keeps_elites_and_decodes_only_new_individuals(rng: Rng) -> None:
    decoder = SortingDecoder()
    brkga = make_brkga(decoder)
    population, fitness = brkga._evaluate(brkga._generate_initial_population(CHROMOSOME_SIZE, rng), INSTANCE)
    population_indexes = brkga._sort_population_indexes(fitness)
    decoder.calls = 0

    next_population, next_fitness = brkga._next_generation(population, fitness, population_indexes, INSTANCE, CHROMOSOME_SIZE, rng)

    elite_indexes = population_indexes[:NUM_ELITE]
    assert next_population.shape == (POPULATION_SIZE, CHROMOSOME_SIZE)
    assert next_fitness.shape == (POPULATION_SIZE,)
    assert np.array_equal(next_population[:NUM_ELITE], population[elite_indexes])
    assert np.array_equal(next_fitness[:NUM_ELITE], fitness[elite_indexes])
    assert decoder.calls == NUM_NON_ELITE
    assert np.all((next_population >= 0) & (next_population < 1))

# Run

def test_run_returns_decoded_best_chromosome_and_its_fitness(rng: Rng) -> None:
    decoder = SortingDecoder()

    chromosome, fitness = make_brkga(decoder, num_generations=20).run(INSTANCE, rng)

    assert chromosome.shape == (CHROMOSOME_SIZE,)
    assert isinstance(fitness, int)
    assert np.all(np.diff(chromosome) >= 0)
    assert decoder.decode(chromosome, INSTANCE)[1] == fitness

def test_run_best_fitness_never_gets_worse_with_more_generations() -> None:
    fitnesses = [
        make_brkga(num_generations=num_generations).run(INSTANCE, np.random.default_rng(0))[1]
        for num_generations in (1, 5, 20, 50)
    ]

    assert fitnesses == sorted(fitnesses, reverse=True)
    assert fitnesses[-1] < fitnesses[0]

def test_run_stops_after_num_generations(rng: Rng) -> None:
    decoder = SortingDecoder()

    make_brkga(decoder, num_generations=7).run(INSTANCE, rng)

    assert decoder.calls == POPULATION_SIZE + 7 * NUM_NON_ELITE

def test_run_stops_after_num_generations_without_improvement(rng: Rng) -> None:
    decoder = ConstantDecoder()

    make_brkga(decoder, num_generations_without_improvement=3).run(INSTANCE, rng)

    assert decoder.calls == POPULATION_SIZE + 3 * NUM_NON_ELITE

def test_run_stops_after_time_limit(rng: Rng) -> None:
    started_at = time.perf_counter()

    make_brkga(time_limit_seconds=0.1).run(INSTANCE, rng)

    assert time.perf_counter() - started_at < 1

def test_run_stops_when_target_gap_is_reached(rng: Rng) -> None:
    decoder = DecreasingDecoder()
    # The best fitness is 1000 - 50 after the initial population and drops by 40 per generation, reaching 830 after 3 generations.
    instance = INSTANCE._replace(best_known_makespan=830)

    _, fitness = make_brkga(decoder, num_generations=100, target_gap=0).run(instance, rng)

    assert fitness == 830
    assert decoder.calls == POPULATION_SIZE + 3 * NUM_NON_ELITE

def test_run_target_gap_allows_fitness_above_best_known(rng: Rng) -> None:
    decoder = ConstantDecoder()
    instance = INSTANCE._replace(best_known_makespan=40)

    make_brkga(decoder, num_generations=100, target_gap=0.05).run(instance, rng)

    assert decoder.calls == POPULATION_SIZE

def test_run_ignores_target_gap_while_not_reached(rng: Rng) -> None:
    decoder = ConstantDecoder()
    instance = INSTANCE._replace(best_known_makespan=41)

    make_brkga(decoder, num_generations=5, target_gap=0).run(instance, rng)

    assert decoder.calls == POPULATION_SIZE + 5 * NUM_NON_ELITE

def test_run_notifies_best_makespan_of_initial_population_and_every_generation(rng: Rng) -> None:
    history = []

    _, fitness = make_brkga(num_generations=7).run(INSTANCE, rng, lambda num_generation, best_makespan: history.append((num_generation, best_makespan)))
    generations = [num_generation for num_generation, _ in history]
    best_makespans = [best_makespan for _, best_makespan in history]

    assert generations == list(range(8))
    assert all(type(best_makespan) is int for best_makespan in best_makespans)
    assert best_makespans == sorted(best_makespans, reverse=True)
    assert best_makespans[-1] == fitness

def test_run_notifies_only_initial_population_when_target_is_reached_immediately(rng: Rng) -> None:
    history = []
    instance = INSTANCE._replace(best_known_makespan=42)

    make_brkga(ConstantDecoder(), num_generations=100, target_gap=0).run(instance, rng, lambda num_generation, best_makespan: history.append((num_generation, best_makespan)))

    assert history == [(0, 42)]

def test_run_stops_when_num_evaluations_is_reached(rng: Rng) -> None:
    decoder = SortingDecoder()

    make_brkga(decoder, num_evaluations=POPULATION_SIZE + 3 * NUM_NON_ELITE).run(INSTANCE, rng)

    assert decoder.calls == POPULATION_SIZE + 3 * NUM_NON_ELITE

def test_run_finishes_the_generation_that_exceeds_num_evaluations(rng: Rng) -> None:
    decoder = SortingDecoder()

    make_brkga(decoder, num_evaluations=POPULATION_SIZE + 2 * NUM_NON_ELITE + 1).run(INSTANCE, rng)

    assert decoder.calls == POPULATION_SIZE + 3 * NUM_NON_ELITE

def test_run_with_num_evaluations_equal_to_population_size_evaluates_only_initial_population(rng: Rng) -> None:
    decoder = SortingDecoder()

    make_brkga(decoder, num_evaluations=POPULATION_SIZE).run(INSTANCE, rng)

    assert decoder.calls == POPULATION_SIZE

class ThreeSchedulesDecoder(SortingDecoder):
    NUM_SCHEDULES_PER_DECODE = 3

def test_run_counts_every_schedule_of_the_decoder_as_an_evaluation(rng: Rng) -> None:
    decoder = ThreeSchedulesDecoder()

    make_brkga(decoder, num_evaluations=3 * (POPULATION_SIZE + 2 * NUM_NON_ELITE)).run(INSTANCE, rng)

    assert decoder.calls == POPULATION_SIZE + 2 * NUM_NON_ELITE

def test_constructor_requires_num_evaluations_to_cover_every_schedule_of_the_initial_population() -> None:
    make_brkga(ThreeSchedulesDecoder(), num_evaluations=3 * POPULATION_SIZE)

    with pytest.raises(ValueError, match=r"num_evaluations must be greater than or equal to population_size \* NUM_SCHEDULES_PER_DECODE \(150\)"):
        make_brkga(ThreeSchedulesDecoder(), num_evaluations=3 * POPULATION_SIZE - 1)
