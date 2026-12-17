#!/usr/bin/env bash
# A first saved still, over REST: first_still.py's still, on a simulated
# server running on a copy of LumaViewPro's data/; how to start one and run
# this: README.md here.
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

# A scope with an XY stage moves over a well; one with focus alone (an LS820)
# takes its still where the sample is.
XY_STAGE=$(call $API/scope/capabilities | jq -r .has_xy_stage)   # 200
if [ "$XY_STAGE" = true ]; then
    MOVE=$(call --json '{"well": "B2"}' $API/scope/motion/start_move_to_well | jq -r .id)   # 202
    call -H 'Prefer: wait=60' $API/jobs/$MOVE | jq -c "$COMPLETED"   # 200
fi
call --json '{"channel": "BF"}' $API/show_channel                         # 200
call --json '{"lit": true}' $API/light_shown_channel                      # 200

# A still is answered its job (202 while it runs, 200 once it has ended); the job's result is the saved files.
JOB=$(call --json '{"bullseye": false, "crosshairs": false}' $API/manual_capture/start_save_still | jq -r .id)   # 202
FILE=$(call -H 'Prefer: wait=60' $API/jobs/$JOB | jq -r "$COMPLETED | .result[0].file.name")   # 200
curl --fail -sS -o still.tiff "$API/files/$FILE"                    # 200: the TIFF, its record inside
echo "Saved $FILE, downloaded as still.tiff"
call --json '{"lit": false}' $API/light_shown_channel                     # 200
