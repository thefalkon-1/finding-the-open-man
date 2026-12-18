#!/usr/bin/env bash
# Download the SkillCorner data, install dependencies, and run the full pipeline.
set -euo pipefail
cd "$(dirname "$0")"

DATA=../opendata-basketball-main
[ -d "$DATA" ] || git clone https://github.com/SkillCorner/opendata-basketball.git "$DATA"
if [ -e "$DATA/.git" ]; then git -C "$DATA" lfs pull; fi

python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt

for s in scripts/0*.py; do
  python "$s"
done

python scripts/render_keita_gif.py
python scripts/render_distance_bands.py
