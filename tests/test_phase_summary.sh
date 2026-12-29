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
cp "$dir/rows" "$dir/original"
jq -c '.tie_decision=if .id==3 then "below" else "changed" end' "$dir/original" >"$dir/rows"
summary | jq -e '.tie_decisions=={below:1,active:1,changed:1}'
jq -c '.tie_decision="unchanged"' "$dir/original" >"$dir/rows"
summary | jq -e '.tie_decisions=={below:0,active:2,changed:0}'
for mode in 'null' '"invalid"' 'false';do
    jq -c --argjson mode "$mode" '.tie_decision=if .id==3 then $mode else "changed" end' "$dir/original" >"$dir/rows"
    if summary 2>"$dir/error";then exit 1;fi
    grep -q "invalid tie decision coverage" "$dir/error"
done
mv "$dir/original" "$dir/rows"
summary | jq -e 'has("tie_decisions")|not'
cp "$dir/0.steps.json" "$dir/original"
cp "$dir/0.steps.json" "$dir/saved"
jq '.first_token_splits=2|.first_schedule_wait_us=12000|.schedule_to_first_token_us=28000' "$dir/saved" >"$dir/0.steps.json"
summary | jq -e '.first_token_splits==2 and .first_schedule_wait_mean_ms==6 and .schedule_to_first_token_mean_ms==14'
for edit in 'del(.first_schedule_wait_us)' '.first_token_splits=1' '.schedule_to_first_token_us=-1' '.first_schedule_wait_us=0.5';do
    jq "$edit" "$dir/0.steps.json" >"$dir/bad"
    mv "$dir/0.steps.json" "$dir/valid"
    mv "$dir/bad" "$dir/0.steps.json"
    if summary 2>"$dir/error";then exit 1;fi
    grep -q 'inconsistent first token timing coverage' "$dir/error"
    mv "$dir/valid" "$dir/0.steps.json"
done
mv "$dir/saved" "$dir/0.steps.json"
jq '.spec_mixed_staged=2 | .spec_mixed_decode_fallback=1' "$dir/original" >"$dir/0.steps.json"
summary | jq -e '.spec_mixed_staged==2 and .spec_mixed_decode_fallback==1'
for change in '.spec_mixed_staged=2' '.spec_mixed_staged=1|.spec_mixed_decode_fallback=-1'; do
    jq "$change" "$dir/original" >"$dir/0.steps.json"
    if summary 2>"$dir/error"; then exit 1; fi
    grep -q 'incomplete speculative mixed plan coverage' "$dir/error"
done
mv "$dir/original" "$dir/0.steps.json"
jq '.target.replicas=2 | .agentx.points[0].xengine += [{idle:true}]' "$dir/receipt" >"$dir/partial"
echo '{"prefill_only_us":0,"decode_only_us":0,"mixed_step_us":0,"step_ms":0,"prefill_steps":0,"decode_steps":0}' >"$dir/1.steps.json"
cp "$dir/0.steps.json" "$dir/active"
cp "$dir/1.steps.json" "$dir/idle"
jq '.first_token_splits=2|.first_schedule_wait_us=300|.schedule_to_first_token_us=800' "$dir/active" >"$dir/0.steps.json"
if scripts/phase-summary "$dir/partial" "$dir/rows" "$dir" 2>"$dir/error";then exit 1;fi
grep -q 'inconsistent first token timing coverage' "$dir/error"
jq '.first_token_splits=0|.first_schedule_wait_us=0|.schedule_to_first_token_us=0' "$dir/idle" >"$dir/1.steps.json"
scripts/phase-summary "$dir/partial" "$dir/rows" "$dir" | jq -e '.first_token_splits==2 and .first_schedule_wait_mean_ms==0.15'
jq '.first_token_splits=0|.first_schedule_wait_us=0|.schedule_to_first_token_us=1' "$dir/idle" >"$dir/1.steps.json"
if scripts/phase-summary "$dir/partial" "$dir/rows" "$dir" 2>"$dir/error";then exit 1;fi
grep -q 'inconsistent first token timing coverage' "$dir/error"
mv "$dir/active" "$dir/0.steps.json"
mv "$dir/idle" "$dir/1.steps.json"
scripts/phase-summary "$dir/partial" "$dir/rows" "$dir" | jq -e '.prefill_ms==12 and .mixed_ms==3'
for i in 0 1; do
    jq -c ".spec_mixed_staged=0 | .spec_mixed_decode_fallback=0" "$dir/$i.steps.json" >"$dir/counts"
    mv "$dir/counts" "$dir/$i.steps.json"
done
scripts/phase-summary "$dir/partial" "$dir/rows" "$dir" | jq -e ".spec_mixed_staged==0 and .spec_mixed_decode_fallback==0"
for field in decode_steps prefill_steps step_ms mixed_step_us spec_mixed_staged spec_mixed_decode_fallback; do
    sed "s/\"$field\":0/\"$field\":1/" "$dir/1.steps.json" >"$dir/bad"
    mv "$dir/1.steps.json" "$dir/valid"
    mv "$dir/bad" "$dir/1.steps.json"
    if scripts/phase-summary "$dir/partial" "$dir/rows" "$dir" 2>"$dir/error"; then exit 1; fi
    grep -q 'missing or inconsistent step durations' "$dir/error"
    mv "$dir/valid" "$dir/1.steps.json"
done
rm "$dir/1.steps.json"
sed -i 's/12000/13000/' "$dir/0.steps.json"
if summary;then exit 1;fi
sed -i 's/13000/12000/' "$dir/0.steps.json"
sed -i 's/"id":3/"id":4/' "$dir/rows"
if summary;then exit 1;fi
