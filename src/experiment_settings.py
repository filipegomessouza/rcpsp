from src.BaseDecoder import BaseDecoder
from src.ChromosomeAdjustmentDecoder import ChromosomeAdjustmentDecoder
from src.Decoder import Decoder
from src.ForwardBackwardDecoder import ForwardBackwardDecoder
from src.Instance import Instance

DECODERS: dict[str, type[BaseDecoder]] = {
    "sgs": Decoder,
    "fbi": ForwardBackwardDecoder,
    "fbi_chromosome_adjustment": ChromosomeAdjustmentDecoder,
}

POPULATION_SIZE_PER_ACTIVITY = 10  # as in Gonçalves, Resende and Mendes (2011)

NUM_EVALUATIONS_BY_GROUP = {
    "j30": 5_000,
    "j60": 50_000,
    "j120": 50_000,
}

def population_size(instance: Instance) -> int:
    return POPULATION_SIZE_PER_ACTIVITY * (len(instance.durations) - 2)

def num_evaluations(group: str) -> int:
    if group not in NUM_EVALUATIONS_BY_GROUP:
        raise ValueError(f"No evaluation budget for instance group '{group}'.")

    return NUM_EVALUATIONS_BY_GROUP[group]
