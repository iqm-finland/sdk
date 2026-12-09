#!/usr/bin/env bash
#MISE description="Test package: iqm-error-reduction-tools"
set -euo pipefail

source "$QCCSW_ROOT/mise/scripts/qccsw-test-common.sh"

uv_pkg_run pytest \
  --timeout=300 \
  --timeout_method=signal \
  ./tests
