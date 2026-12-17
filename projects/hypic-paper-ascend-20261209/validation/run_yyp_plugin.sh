#!/usr/bin/env bash
# Run only under an active MAIN lease on yyp. Never claim a card outside that lease.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
ascend=${ASCEND_WORK_ROOT:-/home/chicaihong/ascend}
: "${MAIN_ROOT:?point MAIN_ROOT to the currently authorized MAIN directory}"
: "${HYPIC_PLAN:?set HYPIC_PLAN to the reviewed native MTP1 ENTRY_PLAN.json}"
: "${HYPIC_SITE:?set HYPIC_SITE to a directory containing the installed wheel}"
manifest=${HYPIC_MANIFEST:-$ascend/hypic-paper-fp32-20261209.igpkv2sv/hypic_32k_tp4_manifest.json}
test -d "$HYPIC_SITE/hypic_ascend"
test -f "$MAIN_ROOT/window.json"
test -f "$MAIN_ROOT/main-device-stage.sh"
test "$(sha256sum "$HYPIC_PLAN" | cut -d' ' -f1)" = 9a23d6d012a5472958b8d328217ddd07961dbf5b9ab6eaa47d4bf5a459df7d4d
case "${1:-short}" in
    strict) extra=(--projection --long --full-body) ;;
    trace) extra=(--long --trace-site "${HYPIC_TRACE_SITE:?set HYPIC_TRACE_SITE to isolated observer site}") ;;
    short) extra=() ;;
    long) extra=(--long) ;;
    document) extra=(--long --full-body) ;;
    legacy) extra=(--legacy-runtime "$ascend/qwen36-runtime.q0sIxomo") ;;
    *) echo "choose strict, trace, short, long, document, or legacy" >&2; exit 64 ;;
esac
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
exec bash "$MAIN_ROOT/main-device-stage.sh" "hypic-plugin-${1:-short}" \
    timeout -k 90s 2400s python3 -B "$here/plugin_smoke.py" \
    --site "$HYPIC_SITE" --manifest "$manifest" --plan "$HYPIC_PLAN" "${extra[@]}"
