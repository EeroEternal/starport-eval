#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=$(mktemp -d)
trap 'rm -rf -- "$d"' EXIT
cat >"$d/driver" <<'DRIVER'
#!/usr/bin/env bash
if [[ -n ${MARKER:-} ]]; then touch "$MARKER"; fi
jq -n --argjson seed "$2" --arg lanes "$3" --arg arm "$1" --arg mode "${MODE:-}" '
{schema:"starport.eval.v1",target:{model:(if $mode=="wrong" then $arm else "m" end),hardware:"x",replicas:2,stack_layer:"edge"},
 agentx:{seed:$seed,profile:"quick",delay_scale:0,
 observe_audit:{parity_ok:($mode!="audit"),request_count_match:($mode!="missing")},
 points:[$lanes|split(",")[]|{concurrency:tonumber,sessions_started:2,
   sessions_completed:(if $mode=="unfinished" then 1 else 2 end),
   failed_turns:(if $mode=="failure" then 1 else 0 end),
   incomplete_streams:(if $mode=="stream" then 1 else 0 end),
   total_turns:2,status_counts:(if $mode=="http" then {"200":1,"503":1} else {"200":2} end)}]}}' >"$4"
DRIVER
chmod +x "$d/driver"
run() { scripts/paired-agentx "$d/$1" "$2" 3,5 "$d/driver"; }
run good 1,2
jq -es 'map(.arm)==["control","candidate","candidate","control"] and .[2].workload.points[0][0]==5' "$d/good/runs.jsonl"
for mode in wrong audit missing failure unfinished stream http; do
    if MODE=$mode run "$mode" 1,2; then exit 1; fi
    test ! -e "$d/$mode/complete"
done
if run duplicate 1,1 || run good 1,2; then exit 1; fi
echo '{"steps":[32,64],"control":{"step":32,"pressure":false,"draft":3},"candidate":{"step":64,"pressure":false,"draft":3}}' >"$d/config"
scripts/paired-agentx "$d/manifest" 1,2 3,5 "$d/driver" "$d/config"
jq -e '(.runs|map(.settings.step))==[32,64,64,32] and all(.runs[];.id|length==64)' "$d/manifest/campaign.json"
scripts/paired-agentx "$d/one-lane" 1,2 8 "$d/driver"
test -e "$d/one-lane/complete"
if run one-seed 1; then exit 1; fi
for invalid in '.batch_threshold=[2]' '.steps=[]' '.steps=[64,32]' '.steps=[32,32,64]' '.steps=[0,32,64]' \
    '.steps=[32,64,2147483648]' '.steps=[32,64,64.1]' '.control.step=128' '.control.step=[32]' \
    '.candidate.pressure=1' '.candidate.draft=0' 'del(.candidate.step)' \
    '.candidate.pressure_ties=false' '.candidate.pressure_ties=true|.candidate.pressure=true' \
    '.control.extra=42' '.control=.candidate'; do
    jq "$invalid" "$d/config" >"$d/bad"
    dir=$(mktemp -d "$d/test.XXXXXX")
    if MARKER="$d/called" scripts/paired-agentx "$dir/out" 1,2 8 "$d/driver" "$d/bad"; then exit 1; fi
    test ! -e "$d/called"
done
jq '.batch_thresholds=[2,4,8]|.candidate.high_batch={threshold:4,tokens:2}' "$d/config" >"$d/adaptive"
scripts/paired-agentx "$d/dynamic" 1,2 8 "$d/driver" "$d/adaptive"
jq -e '.batch_thresholds==[2,4,8] and .runs[1].settings.high_batch.tokens==2' "$d/dynamic/campaign.json"
for invalid in '.candidate.high_batch.tokens=3' '.candidate.high_batch.threshold=1' '.batch_thresholds=[2,2]';do
    jq "$invalid" "$d/adaptive" >"$d/bad"
    dir=$(mktemp -d "$d/grid.XXXXXX")
    if MARKER="$d/called" scripts/paired-agentx "$dir/out" 1,2 8 "$d/driver" "$d/bad";then exit 1;fi
    test ! -e "$d/called"
done
jq '.candidate=.control|.candidate.pressure_ties=true' "$d/config" >"$d/ties"
scripts/paired-agentx "$d/tied" 1,2 8 "$d/driver" "$d/ties"
jq -e '[.runs[].settings|has("pressure_ties")]==[false,true,true,false]' "$d/tied/campaign.json"
jq '.pressure_thresholds=[40,50]|.candidate.pressure_at_percent=40' "$d/ties" >"$d/threshold"
scripts/paired-agentx "$d/load" 1,2 8 "$d/driver" "$d/threshold"
jq -e '.pressure_thresholds==[40,50] and .runs[1].settings.pressure_at_percent==40' "$d/load/campaign.json"
for change in '.pressure_thresholds=[40,100]' '.pressure_thresholds=[50,40]' '.pressure_thresholds=[40,40]' \
    '.candidate.pressure_at_percent=[40]' 'del(.candidate.pressure_ties)' '.candidate.pressure_at_percent=30'; do
    jq "$change" "$d/threshold" >"$d/invalid"
    dir=$(mktemp -d "$d/test.XXXXXX")
    if MARKER="$d/called" scripts/paired-agentx "$dir/out" 1,2 8 "$d/driver" "$d/invalid";then exit 1;fi
    test ! -e "$d/called"
done
jq '.spec_mixed_grid=[16,48]|.candidate.spec_mixed_tokens=48' "$d/config" >"$d/mixed"
scripts/paired-agentx "$d/mixed-run" 1,2 8 "$d/driver" "$d/mixed"
jq -e '.spec_mixed_grid==[16,48] and .runs[1].settings.spec_mixed_tokens==48' "$d/mixed-run/campaign.json"
for change in '.spec_mixed_grid=[48,16]' '.spec_mixed_grid=[48,48]' '.spec_mixed_grid=[48,96]' \
    '.control.spec_mixed_tokens=48' '.candidate.spec_mixed_tokens=24' '.candidate.spec_mixed_tokens=[48]' \
    'del(.spec_mixed_grid)' '.candidate.spec_mixed_tokens=null' '.steps=64'; do
    jq "$change" "$d/mixed" >"$d/invalid"
    dir=$(mktemp -d "$d/test.XXXXXX")
    if MARKER="$d/called" scripts/paired-agentx "$dir/out" 1,2 8 "$d/driver" "$d/invalid" 2>"$d/error";then exit 1;fi
    grep -q "invalid paired settings or step grid" "$d/error"
    test ! -e "$d/called"
done
