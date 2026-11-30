#!/bin/bash
# Rebuilds docs/mx-gb200-throughput.pptx: figures and outline from the stored tables, then the ACCL deck tool, then the drawn table.
cd $(dirname $0); PY=${PY:-$HOME/mx-runs/pyenv/bin/python3}
SK=${SK:-$HOME/.claude/skills/synced/89bc21dc-3f79-4ab1-9ff7-35c38d35a94e_92ede5be-bb06-4da9-a28a-ccb080d50878/accl-slides}
D=../../mx-gb200-throughput.pptx
$PY figs.py && $PY outline.py > /dev/null && $PY $SK/scripts/accl_deck.py build outline.json -o $D && $PY draw.py $D gains.txt && $PY $SK/scripts/accl_deck.py check $D
