#!/usr/bin/env bash
# A still saved nowhere, over REST: still_as_array.py's still, on a
# simulated server running on a copy of LumaViewPro's data/; how to start
# one and run this: README.md here.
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

call --json '{"channel": "BF"}' $API/show_channel                         # 200
call --json '{"lit": true}' $API/light_shown_channel                      # 200

# The still answers when it is taken, never as a job: its record as JSON,
# X-Record-Length bytes, then its pixels, row by row, little-endian, shaped
# by X-Image-Shape and typed by X-Image-Dtype.
curl --fail -sS -D still.headers -o still.bin --json '{"channel": "BF", "measure_saturation": true}' $API/still   # 200
call --json '{"lit": false}' $API/light_shown_channel                     # 200

header() { tr -d '\r' < still.headers | awk -v name="$1" 'tolower($1) == tolower(name ":") { print $2 }'; }
LENGTH=$(header X-Record-Length)
echo "shape $(header X-Image-Shape), $(header X-Image-Dtype), $(header X-Significant-Bits) significant bits"
head -c "$LENGTH" still.bin | jq -c '{held_channel, exposure_ms, dark, saturated_fraction}'
echo "pixels: $(( $(wc -c < still.bin) - LENGTH )) bytes"
