#!/usr/bin/env bash
# Run experiment groups sequentially with the five-seed protocol (0-4).
# The group list is derived from the central registry src/experiments.py, so
# this script, run_variant.py and summarize.py share one source of truth.
# Wrap in screen/tmux for long runs. Usage:
#   bash scripts/run_all.sh [full|smoke] [seeds] [all|main|ablations|promptal|cfp_al] [dry-run]
set -e
MODE="${1:-full}"
SEEDS="${2:-5}"
SCOPE="${3:-all}"
DRY=""
[ "${4:-}" = "dry-run" ] && DRY="--dry-run"
BASE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$BASE"
PY="${PYTHON:-python}"

# Export "key|dataset|trainer" rows from the registry, one per line.
GROUPS_CSV="$($PY - <<'PYEOF'
import sys
sys.path.insert(0, ".")
from src.experiments import PAPER as EXPERIMENTS
for k, s in EXPERIMENTS.items():
    print("%s|%s|%s" % (k, s.dataset, "1" if s.trainer else "0"))
PYEOF
)"

echo "=== SCOPE=$SCOPE MODE=$MODE SEEDS=$SEEDS ==="
while IFS='|' read -r name ds trainer; do
  [ -z "$name" ] && continue
  [ "$trainer" = "0" ] && continue          # sampler-only: no full training entry
  case "$SCOPE" in
    main)      case "$name" in rasa_*|baseline_*) ;; *) continue ;; esac ;;
    promptal)  case "$name" in *promptal*) ;; *) continue ;; esac ;;
    cfp_al)    case "$name" in *cfp_al*) ;; *) continue ;; esac ;;
    baselines) case "$name" in *random|*rep_un|*rep_rep) ;; *) continue ;; esac ;;
    ablations) case "$name" in *random|*rep_un|*rep_rep|rasa_*|baseline_*|*promptal*|*cfp_al*) continue ;; *) : ;; esac ;;
    all)       : ;;
    *)         echo "Unknown scope: $SCOPE" >&2; exit 2 ;;
  esac
  echo "=== START $name $ds $(date) ==="
  "$PY" -u scripts/run_variant.py "$name" "$ds" "$MODE" "$SEEDS" $DRY
  echo "=== END $name $(date) ==="
done <<< "$GROUPS_CSV"
echo "ALL DONE $(date)"
