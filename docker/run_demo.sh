#!/bin/bash
# ROLL headless demo on NCLT slices (see Dockerfile header).
#  1. fetch NCLT slices into $DATA if missing (fetch_nclt_sample.sh)
#  2. convert each session to a rosbag with the upstream scripts/nclt_data2bag_BIN.py (make_bag.py)
#  3. GT mapping on $MAP_SESSION (roll_mapOptimizationGT + FAST_LIO)  -> keyframe map
#  4. ROLL localization on $LOC_SESSION against that map (roll_mapOptmization + FAST_LIO)
#  5. ATE vs NCLT ground truth (eval_loc.py, port of matlab/errorDist.m)
# Prints "[demo] RESULT: PASS" if the localization RMSE < 1 m and >= 80 % of poses are within 1 m.
set -uo pipefail
source /catkin_ws/devel/setup.bash
DATA=${DATA:-/data}
MAP_SESSION=${MAP_SESSION:-2012-02-02}
LOC_SESSION=${LOC_SESSION:-2012-03-17}
OUT=${OUT:-$DATA/roll_out}
PLAY_RATE=${PLAY_RATE:-1.0}
MAX_SEC=${MAX_SEC:-0}
D=/catkin_ws/src/roll/docker
export ROS_MASTER_URI=${ROS_MASTER_URI:-http://localhost:11352}
PORT=${ROS_MASTER_URI##*:}

for s in $MAP_SESSION $LOC_SESSION; do
  [ -s "$DATA/$s/velodyne_hits.bin" ] || "$D/fetch_nclt_sample.sh" "$DATA" "$s"
  if [ ! -s "$DATA/$s/${s}_bin.bag" ]; then
    echo "[demo] converting $s to rosbag (upstream nclt_data2bag_BIN.py)"
    python2 "$D/make_bag.py" "$DATA/$s" "$s" "$MAX_SEC" || { echo "[demo] RESULT: FAIL (bag conversion)"; exit 1; }
  fi
done

roscore -p "$PORT" > /tmp/roscore.log 2>&1 &
RCPID=$!
sleep 4

run_stage() {  # name launchfile bag args...
  local name=$1 lf=$2 bag=$3; shift 3
  echo "[demo] ===== $name: roslaunch $(basename "$lf") $*"
  roslaunch "$lf" "$@" > "$OUT/$name.log" 2>&1 &
  local lpid=$!
  sleep 10
  rosbag play "$bag" --clock -r "$PLAY_RATE" -q -d 2
  echo "[demo] $name: bag finished, letting nodes settle"
  sleep 10
  # Stop the ROLL map node first and let it finish writing its map/poses on shutdown
  # (a SIGINT to roslaunch escalates to SIGTERM after 15 s, which truncates the keyframe map).
  for n in $(rosnode list 2>/dev/null | grep -E '^/roll_map'); do rosnode kill "$n" >/dev/null; done
  for i in $(seq 1 600); do pgrep -f 'devel/lib/roll/roll_map' >/dev/null || break; sleep 1; done
  kill -INT $lpid
  for i in $(seq 1 120); do kill -0 $lpid 2>/dev/null || break; sleep 1; done
  kill -0 $lpid 2>/dev/null && kill -9 $lpid
  grep -aE "Times of entering TMM|Average time consumed|keyframes in total|Map Saving|mapping pose size|Entering temporary|Initial:|ERROR|died" "$OUT/$name.log" | head -40
}

rm -rf "$OUT"; mkdir -p "$OUT"/map/{map_pcd,keyframes} "$OUT"/loc/{map_pcd,keyframes}
run_stage gtmapping $D/launch/gtmapping_headless.launch "$DATA/$MAP_SESSION/${MAP_SESSION}_bin.bag" out:=$OUT/map
NKF=$(ls "$OUT"/map/keyframes/surf*.pcd 2>/dev/null | wc -l)
echo "[demo] GT map: $NKF keyframes saved in $OUT/map/keyframes"
# Upstream format mismatch: mapOptimizationGT writes poses.txt as "time x y z r p y idx indoor"
# but the localization loader (mapOptmization.cpp) reads "x y z r p y idx indoor" -> drop column 1.
if [ "$(awk 'NR==1{print NF}' "$OUT/map/keyframes/poses.txt" 2>/dev/null)" = 9 ]; then
  cp "$OUT/map/keyframes/poses.txt" "$OUT/map/keyframes/poses_with_time.txt"
  awk '{$1=""; sub(/^ /,""); print}' "$OUT/map/keyframes/poses_with_time.txt" > "$OUT/map/keyframes/poses.txt"
  echo "[demo] converted GT-map poses.txt to the 8-column format expected by the localization node"
fi
[ "$NKF" -gt 0 ] || { echo "[demo] RESULT: FAIL (no keyframe map)"; kill $RCPID; exit 1; }

run_stage localization $D/launch/loc_headless.launch "$DATA/$LOC_SESSION/${LOC_SESSION}_bin.bag" map:=$OUT/map out:=$OUT/loc
kill $RCPID 2>/dev/null

echo "[demo] ===== evaluation vs NCLT ground truth ($LOC_SESSION)"
GT=$DATA/$LOC_SESSION/groundtruth_$LOC_SESSION.csv
RES=FAIL
for f in path_mapping path_fusion path_vinsfusion; do
  p=$OUT/loc/map_pcd/$f.txt
  [ -s "$p" ] || continue
  echo "--- $f.txt"
  python2 "$D/eval_loc.py" "$p" "$GT" | tee "$OUT/eval_$f.txt"
done
E=$OUT/eval_path_mapping.txt
if [ -s "$E" ]; then
  RMSE=$(awk '/^RMSE/{print $3}' "$E"); W1=$(awk '/^<1.0 m/{print $3}' "$E")
  awk -v r="$RMSE" -v w="$W1" 'BEGIN{exit !(r+0 < 1.0 && w+0 >= 80)}' && RES=PASS
  echo "[demo] RESULT: $RES (localization RMSE $RMSE m, $W1 % of poses within 1 m)"
else
  echo "[demo] RESULT: FAIL (no localization poses written)"
fi
[ "$RES" = PASS ]
