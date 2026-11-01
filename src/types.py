import numpy as np
import numpy.typing as npt

Chromosome = npt.NDArray[np.float64]    # (chromosome_size,)
Population = npt.NDArray[np.float64]    # (n, chromosome_size)
Fitness = npt.NDArray[np.int64]         # (n,)
Indexes = npt.NDArray[np.intp]          # (n,)
Rng = np.random.Generator
