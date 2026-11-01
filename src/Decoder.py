from src.BaseDecoder import BaseDecoder
from src.types import Chromosome

class Decoder(BaseDecoder):
    def decode(self, chromosome: Chromosome) -> tuple[Chromosome, int]:
        # TODO
        return chromosome, len(chromosome)
