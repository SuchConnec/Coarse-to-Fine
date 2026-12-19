#!/usr/bin/env bash
set -euo pipefail
package=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
"${PYTHON:-python3}" "$package/code/return_report.py" --root "${DATA_ROOT:-/var/tmp/$USER/coarse-to-fine/datasets/repaired640_v03}"
