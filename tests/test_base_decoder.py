import numpy as np
from src.BaseDecoder import BaseDecoder
from src.Instance import Instance
from src.types import Chromosome
from tests.helpers import make_instance

INSTANCE = make_instance(6)

class ReversingDecoder(BaseDecoder):
    def __init__(self) -> None:
        self.calls = 0

    def decode(self, chromosome: Chromosome, instance: Instance) -> tuple[Chromosome, int]:
        self.calls += 1

        return chromosome[::-1], int(chromosome[0] * 1000)

def test_decode_population_decodes_each_chromosome_in_order() -> None:
    decoder = ReversingDecoder()
    population = np.random.default_rng(0).random((5, 4))

    decoded_population, fitness = decoder.decode_population(population, INSTANCE)

    assert decoder.calls == 5
    assert np.array_equal(decoded_population, population[:, ::-1])
    assert np.array_equal(fitness, (population[:, 0] * 1000).astype(np.int64))

def test_decode_population_returns_arrays_with_expected_types() -> None:
    population = np.random.default_rng(0).random((5, 4))

    decoded_population, fitness = ReversingDecoder().decode_population(population, INSTANCE)

    assert decoded_population.shape == (5, 4)
    assert decoded_population.dtype == np.float64
    assert fitness.shape == (5,)
    assert fitness.dtype == np.int64

def test_decode_population_does_not_modify_input() -> None:
    population = np.random.default_rng(0).random((5, 4))
    original = population.copy()

    ReversingDecoder().decode_population(population, INSTANCE)

    assert np.array_equal(population, original)

def test_decode_population_with_empty_population_keeps_chromosome_size() -> None:
    decoded_population, fitness = ReversingDecoder().decode_population(np.empty((0, 4)), INSTANCE)

    assert decoded_population.shape == (0, 4)
    assert fitness.shape == (0,)
