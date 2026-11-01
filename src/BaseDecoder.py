import numpy as np
from abc import ABC, abstractmethod
from src.types import Chromosome, Fitness, Population

class BaseDecoder(ABC):
    @abstractmethod
    def decode(self, chromosome: Chromosome) -> tuple[Chromosome, int]:
        pass

    def decode_population(self, population: Population) -> tuple[Population, Fitness]:
        decoded_population = np.empty_like(population)
        population_fitness = np.empty(len(population), dtype=np.int64)

        for index, chromosome in enumerate(population):
            decoded_population[index], population_fitness[index] = self.decode(chromosome)

        return decoded_population, population_fitness
