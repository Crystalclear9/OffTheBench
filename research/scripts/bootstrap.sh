#!/usr/bin/env bash
# Build the local research datasets from verified input snapshots.
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
sha256sum -c scripts/snapshot.sha256 scripts/panels.sha256 scripts/literature.sha256
mkdir -p assets/fonts
export MPLCONFIGDIR="$PWD/assets/fonts" MPLBACKEND=Agg
./otb.sh scenarios.research.folktables.build
./otb.sh scenarios.research.panels.build
./otb.sh otb.library
