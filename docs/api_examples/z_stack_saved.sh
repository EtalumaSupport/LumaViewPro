#!/usr/bin/env bash
# A saved z-stack, over REST: z_stack_saved.py's stack, on a simulated server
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

# A new install has not been told which objective is mounted, and a saved
# still and a run are refused until it has. Confirm the objective the question
# proposes for the slot in the light path (null without a turret); once the
# scope has been told, it proposes what it was told, and this changes nothing.
OBJECTIVE=$(call $API/current_slot_objective_question | jq -r .proposed)   # 200
SLOT=$(call $API/current_slot_objective_question | jq -r .turret_slot)    # 200: null without a turret
call --json "{\"objective_id\": \"$OBJECTIVE\", \"slot\": $SLOT}" $API/confirm_objective   # 200

MOVE=$(call --json '{"well": "B2"}' $API/scope/motion/start_move_to_well | jq -r .id)   # 202
call -H 'Prefer: wait=60' $API/jobs/$MOVE | jq -c "$COMPLETED"   # 200

# The stack's extent and step, and where the stage sits in it.
call -X PUT --json '{"path": "zstack.range", "value": 20.0}' $API/setting            # 200
call -X PUT --json '{"path": "zstack.step_size", "value": 5.0}' $API/setting         # 200
call -X PUT --json '{"path": "zstack.position", "value": "center"}' $API/setting     # 200
call -X PUT --json '{"channel": "BF", "illumination_ma": 5}' $API/channel_settings   # 200

# A z-stack is a run: its job, then its files' job once the slices are on disk.
RUNNER=$(call --json '{}' $API/protocol_runner | jq -r .handle)         # 200
JOB=$(call --json '{"channel": "BF", "sequence_name": "example_stack"}' $API/handles/ProtocolRunner/$RUNNER/start_zstack | jq -r .id)   # 202
FILES=$(call -H 'Prefer: wait=60' $API/jobs/$JOB | jq -r "$COMPLETED | .files.id")   # 200: "result" the RunOutcome
call -H 'Prefer: wait=60' $API/jobs/$FILES | jq -c "$COMPLETED"   # 200: "result" the RunFiles, once the slices are on disk

RUN_DIR=$(call $API/jobs/$JOB | jq -r .progress.run_dir.name)   # 200
call "$API/live_folder_listing?name=$RUN_DIR"            # 200: a file per slice

# The stack's maximum projection, built into the run's folder: the folder is the
# run's, named as the live folder holds it.
BUILD=$(call --json "{\"folder\": \"$RUN_DIR\", \"zproject\": {\"method\": \"Max\"}}" $API/post_processing/start_build | jq -r .id)   # 202
call -H 'Prefer: wait=60' $API/jobs/$BUILD | jq -c "$COMPLETED | .result.built[0].result.artifact_paths[0]"   # 200: the projection's file
