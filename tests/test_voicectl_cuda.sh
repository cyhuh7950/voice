#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export VOICE_PROFILE=voice-cuda VOICE_CUDA_ENV_FILE=/tmp/voice-cuda-test.env
docker() { printf '%s\n' "$@"; }
export -f docker

for engine in whisper-gpu whisper-komix-v2 cosyvoice; do
  mapfile -t started < <(bash voicectl.sh start "$engine")
  mapfile -t stopped < <(bash voicectl.sh stop "$engine")
  [[ ${started[0]} == compose && ${started[2]} == voice-cuda ]]
  [[ ${started[4]} == */_profiles/wsl-gpu/compose.cdi.yaml ]]
  [[ ${started[6]} == "$VOICE_CUDA_ENV_FILE" ]]
  [[ "${started[*]:7}" == "up -d --no-deps --no-build --pull never $engine" ]]
  [[ "${stopped[*]:7}" == "stop $engine" ]]
done
for args in 'start' 'stop' 'start unknown' 'stop whisper-gpu cosyvoice'; do
  if output=$(bash voicectl.sh $args 2>/dev/null); then exit 1; fi
  [[ -z $output ]]
done
echo 'CUDA per-engine command checks passed'
