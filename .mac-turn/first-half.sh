#!/bin/bash
# The first half of the run of issue 95, alone and in order. TREE= names the commit.
#   nohup caffeinate -is /bin/bash first-half.sh > ~/lwie-versus-night.log 2>&1 &
# Every process is kept as it ends. After a stop the same command goes on: a finished step has a file in OUT/done.
# A file OUT/run/stop ends the run after the process that is running. Remove it before going on.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=$HOME/lwie-versus-night
mkdir -p "$out/done"
step() {  # TRIES STEP...
    tries=$1; shift
    mark=$out/done/$(echo "$*" | tr ' ' '-')
    [ -e "$mark" ] && return 0
    for try in $(seq "$tries"); do
        [ -e "$out/run/stop" ] && { echo "STOPPED before $*"; exit 3; }
        if /bin/bash "$here/run.sh" "$@"; then touch "$mark"; echo "DONE $*"; return 0; fi
        echo "FAILED $* (try $try of $tries)"
    done
    return 1
}
step 1 build || { echo "END: no build"; exit 1; }
step 2 trial || { echo "END: the trial failed"; exit 1; }
failed=
for one in "first depth 8" "first main 8" "first repeat 12" "details"; do
    step 2 $one || failed="$failed [$one]"
done
/bin/bash "$here/run.sh" report
/bin/bash "$here/run.sh" swap
echo "END of the first half.${failed:+ Failed:$failed}"
