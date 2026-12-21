#!/bin/bash
#
# End-to-end manuscript experiment runner (Acta submission).
# Runs the low-data sweep (in-distribution + OOD), cross-regime transfer learning
# sweep, and auxiliary manuscript plots.
#
# All sweep environment variables (SEEDS, PROP_MINS, FEATS, DRY_RUN, N_BOOT, ...)
# pass through to the underlying scripts.

set -euo pipefail
cd "$(dirname "$0")"

./runManuscriptExperiment_low.sh
./runManuscriptExperiment_transfer.sh
./runManuscriptOtherPlots.sh
