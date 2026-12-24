#!/bin/sh
# Builds the note-model environment, .venv-pilot, apart from the toolkit's own .venv (their package versions clash),
# and downloads Riley's five model files where they are missing, each checked by SHA-256.
#   note-models/setup.sh            builds .venv-pilot (about 1.6 GB) and fetches the models (about 500 MB)
#   note-models/setup.sh DIR        builds the environment in DIR instead
#   PYTHON=/path/to/python3.12 note-models/setup.sh
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
kit="$(dirname "$here")"
env="${1:-$kit/.venv-pilot}"
python="${PYTHON:-python3.12}"
models="$HOME/.cache/musictoolkit-pilot/riley"
source="https://huggingface.co/xavriley/midi-transcription-models/resolve/b7bec65a2b860aca72856b0feef58b5df407b777"

if [ -e "$env" ]; then
  echo "$env is already there: delete it first to rebuild it" >&2
  exit 1
fi
"$python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' || { echo "needs Python 3.12: set PYTHON" >&2; exit 1; }
"$python" -m venv "$env"
# --no-deps: the list is complete, and Riley's package asks for its fork without a commit, which pip can't match to a pin.
"$env/bin/python" -m pip install --no-deps -r "$here/requirements.txt"
"$env/bin/python" -m pip install --no-deps --no-build-isolation -e "$kit"

mkdir -p "$models"
while read -r sum file; do
  if [ ! -f "$models/$file" ]; then
    curl -fL --retry 3 -o "$models/$file.part" "$source/$file"
    mv "$models/$file.part" "$models/$file"
  fi
  echo "$sum  $models/$file" | shasum -a 256 -c -
done <<'SUMS'
cbc792a1b6b6002a73ee0a433c0fe5e097ee728034fe2ea70b24bd06b5026e84 filobass_20000_iterations.pth
448cf2c8ea6d4b77f7435f5b9a496211ea60300c5c17fa9c754da764f75f3a6a filosax_25k.pth
50d93dba89bdd3401849bc735614478e83d9f46d21fa3f71d8aca5acc0a52028 guitar-fl.pth
65483e7c0e340a90415b15b520687587698c8c728f5fa470a205f13ee45c6513 guitar-gaps.pth
b20f72053abc15b78f689b2a8b04c0a06529c8466e898b915803a1daa2011b9e piano.pth
SUMS
"$env/bin/python" -m pip check
echo "ready: $env"
