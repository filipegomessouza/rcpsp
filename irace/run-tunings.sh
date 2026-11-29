#!/usr/bin/env bash
# Runs the tuning of the three decoders together (scenario.txt) and the separate tuning of each decoder
# (scenario-<decoder>.txt), one after the other. Each tuning writes its log to irace-<name>.Rdata (set in its scenario) and
# its output to results-<name>.txt. Stops at the first tuning that fails.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

run() {
    local name="$1" scenario="$2"
    echo "$(date '+%F %T') tuning $name"
    irace --scenario "$scenario" > "results-$name.txt" 2>&1
}

run geral scenario.txt

for decoder in sgs fbi fbi_chromosome_adjustment; do
    run "$decoder" "scenario-$decoder.txt"
done

echo "$(date '+%F %T') done"
