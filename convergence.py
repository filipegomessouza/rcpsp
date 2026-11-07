from pathlib import Path
from src.Analysis import Analysis

HISTORY_PATH = Path("results/test_history.csv")
INSTANCE = "j301_1"
RUN = 1
OUTPUT_PATH = Path("results/convergence") / f"{INSTANCE}_run{RUN}.png"

Analysis().convergence_plot(HISTORY_PATH, INSTANCE, RUN, OUTPUT_PATH)

print(f"Saved {OUTPUT_PATH}")
