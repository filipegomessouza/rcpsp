from abc import ABC, abstractmethod
from src.types import Chromosome

class BaseDecoder(ABC):
    @abstractmethod
    def decode(self, chromosome: Chromosome) -> tuple[Chromosome, int]:
        pass
