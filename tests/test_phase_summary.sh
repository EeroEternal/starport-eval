#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dir=$(mktemp -d)
trap 'rm -rf -- "$dir"' EXIT
cat >"$dir/receipt" <<'JSON'
{"schema":"starport.eval.v1","target":{"replicas":1,"label":"fixture"},
"agentx":{"observe_audit":{"last_id":4,"parity_ok":true,"request_count_match":true},
"points":[{"total_turns":2,"failed_turns":0,"incomplete_streams":0,"status_counts":{"200":2},
"replica_requests":{"a":2},"xengine":[{"step_duration_seconds_total":0.02}]}]}}
JSON
cat >"$dir/rows" <<'JSON'
{"schema":"starport.timing.v1","id":3,"replica":"a","status":200,"queue_us":8000,"first_output_us":9000}
{"schema":"starport.timing.v1","id":4,"replica":"a","status":200,"queue_us":null,"first_output_us":5000}
JSON
echo '{"prefill_only_us":12000,"decode_only_us":5000,"mixed_step_us":3000,"step_ms":20}' >"$dir/0.steps.json"
summary(){ scripts/phase-summary "$dir/receipt" "$dir/rows" "$dir"; }
summary |jq -e '.queued==1 and .queue_p95_ms==8 and .gateway_first_p95_ms==9 and .excluding_queue_p95_ms==5 and .prefill_ms==12'
sed -i 's/12000/13000/' "$dir/0.steps.json"
if summary;then exit 1;fi
sed -i 's/13000/12000/' "$dir/0.steps.json"
sed -i 's/"id":3/"id":4/' "$dir/rows"
if summary;then exit 1;fi
