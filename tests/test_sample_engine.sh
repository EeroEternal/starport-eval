#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=$(mktemp -d)
trap 'rm -rf -- "$d"' EXIT
cat >"$d/nvidia-smi" <<'MOCK'
#!/bin/bash
echo '0, 512'
echo '1, 1024'
exec sleep 10
MOCK
cat >"$d/curl" <<'MOCK'
#!/bin/bash
case "${!#}" in
    */metrics) printf 'xengine:kv_cache_usage_perc 0\nxengine:num_requests_running 0\nxengine:num_requests_waiting 0\n';;
    */admin/step-stats)
        ms=0
        steps=0
        if [[ -f $marker && ${!#} == *:8001/* ]]; then ms=$duration; steps=$delta; fi
        if [[ -n ${plans:-} ]];then
            value=11
            if [[ $steps -gt 0 ]];then value=$plans;fi
            if [[ -f $marker && ${!#} == *:8002/* ]];then value=${idle_plans:-11};fi
            extra=
            if [[ -n ${split:-} ]];then
                count=2; wait=300; rest=500
                if [[ $steps -gt 0 ]];then count=$split; wait=${new_wait:-400};rest=800;fi
                extra=$(printf ',"first_token_splits_total":%s,"first_schedule_wait_us_total":%s,"schedule_to_first_token_us_total":%s' "$count" "$wait" "$rest")
            fi
            printf '{"prefill_steps":0,"decode_steps":%s,"step_duration_ms_total":%s,"prefill_only_us_total":0,"decode_only_us_total":%s,"mixed_step_us_total":0,"spec_mixed_staged_total":%s,"spec_mixed_decode_fallback_total":3%s}\n' "$steps" "$ms" "$((ms*1000))" "$value" "$extra"
            exit 0
        fi
        if [[ -n ${phase:-} ]];then
            printf '{"prefill_steps":0,"decode_steps":%s,"step_duration_ms_total":%s,"prefill_only_us_total":0,"decode_only_us_total":%s,"mixed_step_us_total":0}\n' "$steps" "$ms" "$((ms*phase))"
            exit 0
        fi
        printf '{"prefill_steps":0,"decode_steps":%s,"step_duration_ms_total":%s}\n' "$steps" "$ms";;
    *) exit 1;;
esac
MOCK
chmod +x "$d/curl" "$d/nvidia-smi"
run() {
    PATH="$d:$PATH" marker="$d/$1.done" duration="$2" delta="$3" \
        scripts/sample-engine "$d/$1" 0,1 8001,8002 touch "$d/$1.done"
}
run partial 10 2
jq -e '.step_ms==10 and .decode_steps==2' "$d/partial/0.steps.json"
jq -e '.step_ms==0 and .decode_steps==0' "$d/partial/1.steps.json"
if run idle 0 0; then exit 1; fi
if run inconsistent 0 1; then exit 1; fi
phase=1000 run timed 10 2
jq -e '.decode_only_us==10000 and .prefill_only_us==0 and .mixed_step_us==0' "$d/timed/0.steps.json"
if phase=999 run mismatch 10 2; then exit 1; fi
plans=12 run counted 10 2
jq -e '.spec_mixed_staged==1 and .spec_mixed_decode_fallback==0' "$d/counted/0.steps.json"
if plans=10 run reset 10 2; then exit 1; fi
if plans=11.5 run fractional 10 2; then exit 1; fi
if plans=null run missing 10 2; then exit 1; fi
if plans=12 idle_plans=12 run idleplan 10 2; then exit 1; fi
plans=12 split=4 run measured 10 2
jq -e '.first_token_splits==2 and .first_schedule_wait_us==100 and .schedule_to_first_token_us==300' "$d/measured/0.steps.json"
if plans=12 split=4 new_wait=299 run decreased 10 2; then exit 1; fi
if plans=12 split=2 run uncounted 10 2; then exit 1; fi
if plans=12 split=null run partialsplit 10 2; then exit 1; fi
if plans=12 split=3.5 run fractionsplit 10 2; then exit 1; fi
