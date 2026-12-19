#!/bin/bash
# Build the ISA network once on the DTU HPC. Default: Capital Region of Denmark without Bornholm.
# Other place: ISA_PLACE="Leuven, Belgium" bash build_network.sh (ISA_EXCLUDE optional, empty by default then).
# Run on a login node:
#   bash ~/instance-generator/isa-features-plan-implementation/isa_set/hpc/build_network.sh
#
# Writes $ISA_WORK/Capital Region of Denmark/ (default ISA_WORK=/work3/$USER/isa), which every
# instance of the ISA set loads from cache. Log: $ISA_WORK/logs/network.out
# Needs the venv from the setup steps (~/venvs/reqreate, python3/3.11.13).
set -e
WORK=${ISA_WORK:-/work3/$USER/isa}
PLACE=${ISA_PLACE:-"Capital Region of Denmark"}
if [ -z "$ISA_PLACE" ]; then DEFAULT_EXCLUDE="Bornholm Regional Municipality, Denmark"; else DEFAULT_EXCLUDE=""; fi
EXCLUDE=${ISA_EXCLUDE-$DEFAULT_EXCLUDE}
EXCLUDE_ARG=""
[ -n "$EXCLUDE" ] && EXCLUDE_ARG="--exclude '$EXCLUDE'"
# ISA_WALK_MODEL=formula skips the OSM walk network (decision D10); configs must then set "walk_model": "formula".
WALK_MODEL=${ISA_WALK_MODEL:-graph}
mkdir -p "$WORK/logs"
# The build is single-threaded Python (no Ray on the cluster): 1 core. Measured on 2026-10-27
# (4-core run): Max Memory 4.4 GB, 3.3 h wall, of which most was waiting for Overpass retries.
bsub -J isa_network -q hpc -n 1 -R "rusage[mem=6GB]" -M 6GB -W 12:00 \
     -o "$WORK/logs/network.out" -e "$WORK/logs/network.err" \
     "module load python3/3.11.13; source $HOME/venvs/reqreate/bin/activate; cd '$WORK'; \
      /usr/bin/time -v python -m REQreate.cli network '$PLACE' $EXCLUDE_ARG --walk-model $WALK_MODEL"
echo "submitted; follow with: tail -f '$WORK/logs/network.out'"
