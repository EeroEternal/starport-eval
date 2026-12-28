#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dir=$(mktemp -d)
trap 'rm -rf -- "$dir"' EXIT
for i in 1 2; do
  jq -nc --arg model "m$i" '{schema:"starport.eval.v1",target:{model:$model},agentx:{points:[
    {total_turns:16,status_counts:{"200":16},total_prompt_tokens:160,total_completion_tokens:32,
     failed_turns:0,incomplete_streams:0,sessions_completed:16,sessions_started:16}]}}' > "$dir/$i.json"
  jq -nc --argjson n "$i" 'range(1;17) as $k | {schema:"starport.v1",id:(($n-1)*16+$k),
    model:("m"+($n|tostring)),status:200,prompt:10,completion:2}' >>"$dir/rows.jsonl"
done
audit(){ scripts/mixed-audit "$dir" 0 2; }
audit | jq -e 'all(.[];.metering and .complete)'
sed -i '1s/"status":200/"status":429/' "$dir/rows.jsonl"
audit | jq -e '.[0].metering==false and .[0].complete==false and .[1].complete'
sed -i '1d' "$dir/rows.jsonl"
if audit; then exit 1; fi

jq -cs 'to_entries[] | .value + {id:(.key+1)}' "$dir/rows.jsonl" >"$dir/reindexed"
mv "$dir/reindexed" "$dir/rows.jsonl"
audit | jq -e '.[0] | .metering==false and .complete==false'
cp "$dir/1.json" "$dir/base"
for code in 429 503 0; do
  jq --arg code "$code" '.agentx.points[0] |=
    (.status_counts={"200":15,($code):1} | .failed_turns=1 |
     .total_prompt_tokens=150 | .total_completion_tokens=30)' "$dir/base" >"$dir/1.json"
  audit | jq -e '.[0].metering and .[0].unobserved==1 and (.[0].complete|not) and .[1].complete'
done
sed -i '1s/"completion":2/"completion":1/' "$dir/rows.jsonl"
audit | jq -e '.[0].metering==false'
