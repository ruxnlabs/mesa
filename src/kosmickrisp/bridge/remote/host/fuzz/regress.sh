#!/bin/sh
# usage: regress.sh [PROGRAM]    (plays regress/*.kdmp; status 0 when each ends as it should)
#
# PROGRAM is kosm_host_fuzz as build.sh made it (default /tmp/kfz/kosm_host_fuzz).
# Every input must leave the helper running and the sentinel committing; an
# input named *-refused.kdmp must have its context refused, any other none.
# Played under Metal's validation layer (MTL_DEBUG_LAYER=1): its assertions
# end the program, and some inputs are bad only by its rules.
P=${1:-/tmp/kfz/kosm_host_fuzz}
D=$(cd "$(dirname "$0")" && pwd)/regress
export ASAN_OPTIONS=${ASAN_OPTIONS:-handle_abort=1:detect_leaks=0} MTL_DEBUG_LAYER=${MTL_DEBUG_LAYER:-1}
out=$("$P" run "$D"/*.kdmp 2>&1); st=$?
echo "$out" | grep -E 'refused,|kdmp:' | cut -c1-240
bad=0
[ $st -eq 0 ] || { echo "regress: the program ended with status $st"; echo "$out" | grep -E 'SUMMARY|failed assertion|FUZZ'; bad=1; }
for f in "$D"/*.kdmp; do
	l=$(echo "$out" | grep -F "$f:") || { echo "regress: $(basename "$f") not played"; bad=1; continue; }
	n=$(echo "$l" | sed -E 's/.* ([0-9]+) refused.*/\1/')
	case $f in *-refused.kdmp) [ "$n" -ge 1 ] ;; *) [ "$n" -eq 0 ] ;; esac || { echo "regress: $(basename "$f"): $n refused"; bad=1; }
	echo "$l" | grep -q 'sentinel ok' || { echo "regress: $(basename "$f"): sentinel lost"; bad=1; }
done
[ $bad -eq 0 ] && echo "regress: $(ls "$D"/*.kdmp | wc -l | tr -d ' ') inputs as they should be"
exit $bad
