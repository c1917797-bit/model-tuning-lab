#!/usr/bin/env bash
# S95 reopens S94 on one card, adding device-side error diagnostics only.
# Keep all device logs beside the private failed invocation on yyp.
set -eCuo pipefail
umask 077
cd "$(dirname "$0")"
: "${QWEN_RUN_EVIDENCE:?}"
[[ $# == 5 && $3 == 0 && $ASCEND_RT_VISIBLE_DEVICES == 0 ]]
export ASCEND_GLOBAL_LOG_LEVEL=3 ASCEND_SLOG_PRINT_TO_STDOUT=1
exec bash worker94.sh "$@"
