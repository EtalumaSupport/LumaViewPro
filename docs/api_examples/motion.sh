#!/usr/bin/env bash
# Moving the focus, the stage and the turret, over REST: motion.py's moves,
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

# Z's travel, in um: a move outside it is refused before anything drives.
call "$API/scope/motion/axis_limits?axis=Z"              # 200: {"max_um": ..., "min_um": ...}
# A move is its start_ form, answered 202 with its job; the job ends when the
# move has. Z approaches its target from below.
MOVE=$(call --json '{"z_um": 4000.0}' $API/scope/motion/start_move_z | jq -r .id)   # 202
call -H 'Prefer: wait=60' $API/jobs/$MOVE | jq -c "$COMPLETED"   # 200
call $API/scope/motion/axis_positions                    # 200: each axis's position_um and state

CAPABILITIES=$(call $API/scope/capabilities)             # 200
if [ "$(jq -r .has_xy_stage <<< "$CAPABILITIES")" = true ]; then
    # X and Y in stage um, as one request; then on the plate, by well.
    MOVE=$(call --json '{"x_um": 60000.0, "y_um": 40000.0}' $API/scope/motion/start_move_xy | jq -r .id)   # 202
    call -H 'Prefer: wait=60' $API/jobs/$MOVE | jq -c "$COMPLETED"   # 200
    MOVE=$(call --json '{"well": "B2"}' $API/scope/motion/start_move_to_well | jq -r .id)   # 202
    call -H 'Prefer: wait=60' $API/jobs/$MOVE | jq -c "$COMPLETED"   # 200
    call $API/plate_position                             # 200: X, Y in plate mm; Z in um

    # A move's job is stopped by its own route; the stop halts every axis
    # where it is. A stopped move's job ends "stopped", its error the
    # MoveStoppedError notice; a move that had already arrived ends
    # "completed".
    MOVE=$(call --json '{"x_um": 10000.0, "y_um": 10000.0}' $API/scope/motion/start_move_xy | jq -r .id)   # 202
    call -X POST $API/jobs/$MOVE/stop                    # 202: the job; 200 once it has ended
    call -H 'Prefer: wait=60' $API/jobs/$MOVE | jq -c 'if .status == "completed" or .status == "stopped" then {status, reason: .error.reason} else error("the move ended \(.status): \(.error)") end'   # 200
fi

if [ "$(jq -r .has_turret <<< "$CAPABILITIES")" = true ]; then
    # The turret moves by slot: Z lowered, the turret turned, Z put back.
    MOVE=$(call --json '{"slot": 2}' $API/scope/motion/start_move_turret | jq -r .id)   # 202
    call -H 'Prefer: wait=60' $API/jobs/$MOVE | jq -c "$COMPLETED"   # 200
    call $API/scope/motion/turret_status                 # 200: {"state": ..., "slot": 2}
fi
