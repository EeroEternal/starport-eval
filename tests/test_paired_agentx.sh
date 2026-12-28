#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
d=$(mktemp -d)
trap 'rm -rf -- "$d"' EXIT
cat >"$d/driver" <<'DRIVER'
#!/usr/bin/env bash
jq -n --argjson seed "$2" --arg lanes "$3" --arg arm "$1" --arg mode "${MODE:-}" '
{schema:"starport.eval.v1",target:{model:(if $mode=="wrong" then $arm else "m" end),hardware:"x",replicas:2,stack_layer:"edge"},
 agentx:{seed:$seed,profile:"quick",delay_scale:0,observe_audit:{parity_ok:($mode!="audit")},
 points:[$lanes|split(",")[]|{concurrency:tonumber,sessions_started:2}]}}' >"$4"
DRIVER
chmod +x "$d/driver"
run() { scripts/paired-agentx "$d/$1" "$2" 3,5 "$d/driver"; }
run good 1,2
jq -es 'map(.arm)==["control","candidate","candidate","control"] and .[2].workload.points[0][0]==5' "$d/good/runs.jsonl"
for mode in wrong audit; do
    if MODE=$mode run "$mode" 1,2; then exit 1; fi
    test ! -e "$d/$mode/complete"
done
if run duplicate 1,1 || run good 1,2; then exit 1; fi
echo '{"steps":[32,64],"control":{"step":32,"pressure":false,"draft":3},"candidate":{"step":64,"pressure":false,"draft":3}}' >"$d/config"
scripts/paired-agentx "$d/manifest" 1,2 3,5 "$d/driver" "$d/config"
jq -e '(.runs|map(.settings.step))==[32,64,64,32] and all(.runs[];.id|length==64)' "$d/manifest/campaign.json"
