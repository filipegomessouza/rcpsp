from src.BaseDecoder import BaseDecoder
from src.Instance import Instance
from src.types import Chromosome

class Decoder(BaseDecoder):
    def decode(self, chromosome: Chromosome, instance: Instance) -> tuple[Chromosome, int]:
        # TODO
        return chromosome, len(chromosome)
