from pathlib import Path
from src.Analysis import Analysis

HISTORY_PATH = Path("results/test_history.csv")
INSTANCE = "j301_1"
TARGET_MAKESPAN = 43
OUTPUT_PATH = Path("results/ttt") / f"{INSTANCE}_target{TARGET_MAKESPAN}.png"

Analysis().ttt_plot(HISTORY_PATH, INSTANCE, TARGET_MAKESPAN, OUTPUT_PATH)

print(f"Saved {OUTPUT_PATH}")
