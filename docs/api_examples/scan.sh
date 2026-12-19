#!/usr/bin/env bash
# A scan of two wells whose images are kept, over REST: scan.py's scan,
# on a simulated server running on a copy of LumaViewPro's data/; how to
# start one and run this: README.md here.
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

# A new install has not been told which objective is mounted, and a saved
# still and a run are refused until it has. Confirm the objective the question
# proposes for the slot in the light path (null without a turret); once the
# scope has been told, it proposes what it was told, and this changes nothing.
OBJECTIVE=$(call $API/current_slot_objective_question | jq -r .proposed)   # 200
SLOT=$(call $API/current_slot_objective_question | jq -r .turret_slot)    # 200: null without a turret
call --json "{\"objective_id\": \"$OBJECTIVE\", \"slot\": $SLOT}" $API/confirm_objective   # 200: true if the objective changed, false if the scope knew it

call -X PUT --json '{"channel": "BF", "acquire": "image", "illumination_ma": 5}' $API/channel_settings   # 200: BF's settings
PROTOCOL=$(call --json '{}' $API/create_empty_protocol | jq -r .handle)        # 200
MOVE=$(call --json '{"well": "B2"}' $API/scope/motion/start_move_to_well | jq -r .id)   # 202
call -H 'Prefer: wait=60' $API/jobs/$MOVE | jq -c "$COMPLETED"   # 200
call --json "{\"protocol\": \"$PROTOCOL\", \"channels\": [\"BF\"]}" $API/add_step   # 200
MOVE=$(call --json '{"well": "B3"}' $API/scope/motion/start_move_to_well | jq -r .id)   # 202
call -H 'Prefer: wait=60' $API/jobs/$MOVE | jq -c "$COMPLETED"   # 200
call --json "{\"protocol\": \"$PROTOCOL\", \"channels\": [\"BF\"]}" $API/add_step   # 200

# A run is answered 202 with its job, which ends as the run lets go of the
# scope; the job's files job ends once the run's images are on disk.
JOB=$(call --json "{\"protocol\": \"$PROTOCOL\"}" $API/protocol_runner/start_single_scan | jq -r .id)   # 202
# The run holds its protocol, so its handle is forgotten here: the server
# holds a handle until a client forgets it, and refuses a new one at 1000.
# Forgetting lets go of the id, never of the protocol or the run.
call -X DELETE $API/handles/Protocol/$PROTOCOL   # 204
FILES=$(call -H 'Prefer: wait=60' $API/jobs/$JOB | jq -r "$COMPLETED | .files.id")   # 200: "result" the RunOutcome
WRITTEN=$(call -H 'Prefer: wait=60' $API/jobs/$FILES | jq -c "$COMPLETED")   # 200: "result" the RunFiles, once the images are on disk
printf '%s\n' "$WRITTEN"

# The run's folder, by its name under the live folder, as the RunFiles names
# it, and its first image. An image's name is the run's to choose (on a scope
# with a turret it carries the objective), so it is read from the listing,
# never built.
RUN_DIR=$(printf '%s\n' "$WRITTEN" | jq -r .result.run_dir.name)
LISTING=$(call "$API/live_folder_listing?name=$RUN_DIR")   # 200: the images, the protocol, the record
printf '%s\n' "$LISTING"
FIRST=$(printf '%s\n' "$LISTING" | jq -r '[.[] | select(.name | endswith(".tiff"))][0].name')
curl --fail -sS -o first.tiff "$API/files/$FIRST"   # 200
