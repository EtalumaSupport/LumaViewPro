#!/usr/bin/env bash
# Stopping a run, over REST: stop_a_run.py's run, on a simulated server
# running on a copy of LumaViewPro's data/; how to start one and run this:
# README.md here.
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
# A job a stop ended reads "stopped", its result kept.
STOPPED='if .status == "stopped" then . else error("the job ended \(.status): \(.error)") end'

# A new install has not been told which objective is mounted, and a saved
# still and a run are refused until it has. Confirm the objective the question
# proposes for the slot in the light path (null without a turret); once the
# scope has been told, it proposes what it was told, and this changes nothing.
OBJECTIVE=$(call $API/current_slot_objective_question | jq -r .proposed)   # 200
SLOT=$(call $API/current_slot_objective_question | jq -r .turret_slot)    # 200: null without a turret
call --json "{\"objective_id\": \"$OBJECTIVE\", \"slot\": $SLOT}" $API/confirm_objective   # 200: true if the objective changed, false if the scope knew it

# A brightfield step at each of three wells, a scan every 60 s for an hour.
call -X PUT --json '{"channel": "BF", "acquire": "image", "illumination_ma": 5}' $API/channel_settings   # 200: BF's settings
PROTOCOL=$(call --json '{}' $API/create_empty_protocol | jq -r .handle)        # 200
MOVE=$(call --json '{"well": "B2"}' $API/scope/motion/start_move_to_well | jq -r .id)   # 202
call -H 'Prefer: wait=60' $API/jobs/$MOVE | jq -c "$COMPLETED"   # 200
call --json "{\"protocol\": \"$PROTOCOL\", \"channels\": [\"BF\"]}" $API/add_step   # 200
MOVE=$(call --json '{"well": "B3"}' $API/scope/motion/start_move_to_well | jq -r .id)   # 202
call -H 'Prefer: wait=60' $API/jobs/$MOVE | jq -c "$COMPLETED"   # 200
call --json "{\"protocol\": \"$PROTOCOL\", \"channels\": [\"BF\"]}" $API/add_step   # 200
MOVE=$(call --json '{"well": "B4"}' $API/scope/motion/start_move_to_well | jq -r .id)   # 202
call -H 'Prefer: wait=60' $API/jobs/$MOVE | jq -c "$COMPLETED"   # 200
call --json "{\"protocol\": \"$PROTOCOL\", \"channels\": [\"BF\"]}" $API/add_step   # 200
call --json "{\"protocol\": \"$PROTOCOL\", \"period_s\": 60.0, \"duration_s\": 3600.0}" $API/set_protocol_schedule   # 200

# Where a poll of the events begins, read before the run starts so none of its events is missed.
AFTER=$(call $API/events/held | jq -r .next)   # 200
JOB=$(call --json "{\"protocol\": \"$PROTOCOL\"}" $API/protocol_runner/start_protocol | jq -r .id)   # 202
# The run holds its protocol, so its handle is forgotten here: the server
# holds a handle until a client forgets it, and refuses a new one at 1000.
# Forgetting lets go of the id, never of the protocol or the run.
call -X DELETE $API/handles/Protocol/$PROTOCOL   # 204

# Poll the events, each poll after the last, until this run's first scan_ended:
# for a minute at most, then the run is stopped all the same.
for _ in {1..60}; do
    HELD=$(call "$API/events/held?after=$AFTER")   # 200
    jq -e --arg job "$JOB" 'any(.events[]; .event == "scan_ended" and .data.run.job == $job)' <<< "$HELD" > /dev/null && break
    AFTER=$(jq -r .next <<< "$HELD")
    sleep 1
done

# The job's stop only asks, and the run ends on its own.
call -X POST $API/jobs/$JOB/stop                         # 202
# The run's images keep writing after it ends: wait on its files job too.
RUN=$(call -H 'Prefer: wait=60' $API/jobs/$JOB | jq -c "$STOPPED")   # 200: the job stopped, its "result" the run aborted, "reason" stopped
jq -c '.result | {status, reason}' <<< "$RUN"
FILES=$(jq -r .files.id <<< "$RUN")
call -H 'Prefer: wait=60' $API/jobs/$FILES | jq -c "$COMPLETED"   # 200: "result" the RunFiles, once the images are on disk
