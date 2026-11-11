import numpy as np
from abc import ABC, abstractmethod
from src.Instance import Instance
from src.types import Chromosome, Fitness, Population

class BaseDecoder(ABC):
    NUM_SCHEDULES_PER_DECODE = 1  # schedules generated to decode one chromosome, counted as evaluations by the BRKGA

    @abstractmethod
    def decode(self, chromosome: Chromosome, instance: Instance) -> tuple[Chromosome, int]:
        pass

    def decode_population(self, population: Population, instance: Instance) -> tuple[Population, Fitness]:
        decoded_population = np.empty_like(population)
        population_fitness = np.empty(len(population), dtype=np.int64)

        for index, chromosome in enumerate(population):
            decoded_population[index], population_fitness[index] = self.decode(chromosome, instance)

        return decoded_population, population_fitness
