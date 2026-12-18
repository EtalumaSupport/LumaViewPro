#!/usr/bin/env bash
# Channels with their own current, exposure and gain, over REST:
# channel_settings.py's stills, on a simulated server running on a copy of
# LumaViewPro's data/; how to start one and run this: README.md here.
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

MOVE=$(call --json '{"well": "B2"}' $API/scope/motion/start_move_to_well | jq -r .id)   # 202
call -H 'Prefer: wait=60' $API/jobs/$MOVE | jq -c "$COMPLETED"   # 200

# Brightfield's settings, in one write; a key left out is left as it is.
# Showing the channel puts them on the camera.
call -X PUT --json '{"channel": "BF", "illumination_ma": 5, "exposure_ms": 2.0, "gain_db": 1.0}' $API/channel_settings   # 200: BF's settings
call --json '{"channel": "BF"}' $API/show_channel                                 # 200
call --json '{"lit": true}' $API/light_shown_channel                              # 200
BF_JOB=$(call --json '{"bullseye": false, "crosshairs": false}' $API/manual_capture/start_save_still | jq -r .id)   # 202
call -H 'Prefer: wait=60' $API/jobs/$BF_JOB | jq -c "$COMPLETED"   # 200: the still, its frame held for BF
call --json '{"lit": false}' $API/light_shown_channel                             # 200

# The same for a fluorescence channel.
call -X PUT --json '{"channel": "Ex488", "illumination_ma": 300, "exposure_ms": 100.0, "gain_db": 10.0}' $API/channel_settings   # 200
call --json '{"channel": "Ex488"}' $API/show_channel                                 # 200
call --json '{"lit": true}' $API/light_shown_channel                                 # 200
EX488_JOB=$(call --json '{"bullseye": false, "crosshairs": false}' $API/manual_capture/start_save_still | jq -r .id)   # 202
call -H 'Prefer: wait=60' $API/jobs/$EX488_JOB | jq -c "$COMPLETED"   # 200
call --json '{"lit": false}' $API/light_shown_channel                                # 200

# A still is of the shown channel, lit by its own LED alone. With brightfield
# shown and lit, a raw camera write stands for the next still, which holds no
# channel's settings.
call --json '{"channel": "BF"}' $API/show_channel                         # 200
call --json '{"lit": true}' $API/light_shown_channel                      # 200
call -X PUT --json '{"exposure_ms": 1.5}' $API/scope/camera/exposure_ms   # 200: 1.5
call -X PUT --json '{"gain_db": 3.0}' $API/scope/camera/gain_db           # 200: 3.0
RAW_JOB=$(call --json '{"bullseye": false, "crosshairs": false}' $API/manual_capture/start_save_still | jq -r .id)   # 202
call -H 'Prefer: wait=60' $API/jobs/$RAW_JOB | jq -c "$COMPLETED"   # 200
call --json '{"lit": false}' $API/light_shown_channel    # 200
