#!/usr/bin/env bash
# Compatibility entry point; new commands should use run_sft_formal.sh.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$SCRIPT_DIR/run_sft_formal.sh" "$@"
