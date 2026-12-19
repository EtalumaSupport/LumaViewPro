#!/usr/bin/env bash
# Hearing the scope and a run over REST: listen.py's scan, heard on the
# event stream of a simulated server running on a copy of LumaViewPro's
# data/; how to start one and run this: README.md here.
# The scope has already run the startup motion.
# Each line's comment is the status it answers.

set -euo pipefail

# The server: this computer's, on the port LVP_PORT names (8000 as shipped).
API="http://127.0.0.1:${LVP_PORT:-8000}/api/v1"
# Each call passes its answer on. An answer it did not expect, a problem
# among them, it prints to stderr and ends the script.
call() {
    local answer
    answer=$(curl --fail-with-body -sS "$@") || { printf '%s\n' "$answer" >&2; return 1; }
    printf '%s\n' "$answer"
}
# A native jq.exe under Git Bash ends its lines CRLF, and bash keeps the CR
# in a variable read from it; -b keeps the line ends as jq made them.
case "$(uname -s)" in MINGW* | MSYS* | CYGWIN*) jq() { command jq -b "$@"; } ;; esac
# A job's read answers 200 however the job ended, so its end is checked:
# this passes the job on, or fails naming how it ended.
COMPLETED='if .status == "completed" then . else error("the job ended \(.status): \(.error)") end'

# The stream, held open in the background for the whole script, written to
# events.txt as it arrives. Its first event is status, so once that is in
# the file the stream is open and nothing after it is missed.
curl --fail -sS -N -o events.txt $API/events &   # 200: text/event-stream
STREAM=$!
trap 'kill $STREAM 2> /dev/null' EXIT
for _ in {1..50}; do grep -qs '^event: status' events.txt && break; sleep 0.1; done
grep -qs '^event: status' events.txt || { echo 'the event stream did not open' >&2; exit 1; }
# Each event as one JSON line, {"event": <its name>, "data": <its record>}.
AS_JSON='/^event:/ { sub(/^event: ?/, ""); name = $0 } /^data:/ { sub(/^data: ?/, ""); print "{\"event\": \"" name "\", \"data\": " $0 "}" }'
events() { tr -d '\r' < events.txt | awk "$AS_JSON"; }

# A run is refused until the scope knows which objective is mounted (scan.sh).
OBJECTIVE=$(call $API/current_slot_objective_question | jq -r .proposed)   # 200
SLOT=$(call $API/current_slot_objective_question | jq -r .turret_slot)    # 200: null without a turret
call --json "{\"objective_id\": \"$OBJECTIVE\", \"slot\": $SLOT}" $API/confirm_objective   # 200: true if the objective changed, false if the scope knew it

# One outcome on purpose: a current past the LED board's limit is set at the
# limit, and the stream sends the notice as an outcome event.
call -X PUT --json '{"channel": "Ex488", "illumination_ma": 100000}' $API/channel_settings   # 200: Ex488's settings, at the limit
call -X PUT --json '{"channel": "BF", "acquire": "image", "illumination_ma": 5}' $API/channel_settings   # 200: BF's settings
PROTOCOL=$(call --json '{}' $API/create_empty_protocol | jq -r .handle)        # 200
MOVE=$(call --json '{"well": "B2"}' $API/scope/motion/start_move_to_well | jq -r .id)   # 202
call -H 'Prefer: wait=60' $API/jobs/$MOVE | jq -c "$COMPLETED"   # 200
call --json "{\"protocol\": \"$PROTOCOL\", \"channels\": [\"BF\"]}" $API/add_step   # 200
MOVE=$(call --json '{"well": "B3"}' $API/scope/motion/start_move_to_well | jq -r .id)   # 202
call -H 'Prefer: wait=60' $API/jobs/$MOVE | jq -c "$COMPLETED"   # 200
call --json "{\"protocol\": \"$PROTOCOL\", \"channels\": [\"BF\"]}" $API/add_step   # 200

JOB=$(call --json "{\"protocol\": \"$PROTOCOL\"}" $API/protocol_runner/start_single_scan | jq -r .id)   # 202
# The run holds its protocol, so its handle is forgotten here: the server
# holds a handle until a client forgets it, and refuses a new one at 1000.
# Forgetting lets go of the id, never of the protocol or the run.
call -X DELETE $API/handles/Protocol/$PROTOCOL   # 204
# A poll reads where the run has got: the job at once, its progress the run's.
for _ in {1..600}; do
    READ=$(call -H 'Prefer: respond-async' $API/jobs/$JOB)   # 200: the job as it stands
    [ "$(jq -r .status <<< "$READ")" = running ] || break
    jq -c '.progress | {step_index, scans_remaining}' <<< "$READ"
    sleep 0.2
done
FILES=$(call -H 'Prefer: wait=60' $API/jobs/$JOB | jq -r "$COMPLETED | .files.id")   # 200: "result" the RunOutcome
call -H 'Prefer: wait=60' $API/jobs/$FILES | jq -c "$COMPLETED | .result"   # 200: the RunFiles

# The run's two jobs each end with a job_ended event, in no fixed order;
# once both have been sent, the stream has sent everything of this run's.
ENDED='[.[] | select(.event == "job_ended") | .data.id] as $ids | any($ids[]; . == $run) and any($ids[]; . == $files)'
both_ended() { events | jq -se --arg run "$JOB" --arg files "$FILES" "$ENDED" > /dev/null; }
for _ in {1..50}; do both_ended && break; sleep 0.1; done
both_ended || { echo "the stream sent no job_ended for job $JOB and its files" >&2; exit 1; }

events > events.jsonl
jq -c 'select(.event == "outcome") | .data | {kind, reason, title}' events.jsonl
jq -rs '[.[] | select(.event == "position") | .data.axis] | group_by(.)[] | "position \(.[0]): \(length) changes"' events.jsonl
# A run's events carry the job of the run that sent them.
jq -r --arg job "$JOB" 'select(.data.run?.job? == $job) | "run event: \(.event)"' events.jsonl
