#!/usr/bin/env bash
# Refusals over REST, refusals_and_faults.py's request and restart ones,
# on a simulated server running on a copy of LumaViewPro's data/; how to start
# one and run this: README.md here.
# The server has already homed the scope, so the state refusal of a move
# before homing is not shown here.
# Each line's comment is the status it answers, and for a problem its reason.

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
# A refusal shown on purpose: curl fails on it and the script goes on, so the
# answer is checked to be the refusal named, or the script fails.
REFUSAL='if .reason == $reason then . else error("not refused \($reason): \(.)") end'
# A job's read answers 200 however the job ended, so its end is checked:
# this passes the job on if it failed with the problem named, or fails.
FAILED='if .status == "failed" and .error.reason == $reason then . else error("the job did not fail \($reason): \(.)") end'

# The request: a move past the stage's travel is 422, whatever the scope's state.
ANSWER=$(curl --fail-with-body -sS --json '{"z_um": 1000000.0}' $API/scope/motion/start_move_z || true)   # 422 position_out_of_range
jq -ce --arg reason position_out_of_range "$REFUSAL" <<< "$ANSWER"

# The camera's cable pulled, by the simulator.
call --json '{}' $API/scope/simulation/remove_camera     # 200
call $API/scope/unconnected_parts                        # 200: ["camera"]

# A still is answered its job (202 while it runs, 200 once it has ended); the job fails with the problem.
call --json '{"channel": "BF"}' $API/show_channel                         # 200
call --json '{"lit": true}' $API/light_shown_channel                      # 200
JOB=$(call --json '{"bullseye": false, "crosshairs": false}' $API/manual_capture/start_save_still | jq -r .id)   # 202
call -H 'Prefer: wait=60' $API/jobs/$JOB | jq -ce --arg reason not_connected "$FAILED"   # 200: "status": "failed", its "error" not_connected
call --json '{"lit": false}' $API/light_shown_channel                     # 200
