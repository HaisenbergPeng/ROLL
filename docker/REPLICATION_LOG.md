---
venue: IROS
year: 2022
repo: HaisenbergPeng__ROLL
url: https://github.com/HaisenbergPeng/ROLL
commit: 9775240
paper: "ROLL: Long-Term Robust LiDAR-based Localization With Temporary Mapping in Changing Environments"
languages: C++, Python (bag conversion), MATLAB (evaluation)
ros: "ROS 1 Melodic (upstream: Kinetic)"
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/fetch_nclt_sample.sh, docker/make_bag.py, docker/eval_loc.py, docker/launch/gtmapping_headless.launch, docker/launch/loc_headless.launch, docker/livox_ros_driver/
base_image: ros:melodic-ros-base-bionic
gpu_required: "no"
data: downloaded NCLT slices of 2012-02-02 and 2012-03-17 (GT csv, IMU+GPS csv from sensor tarballs, first ~0.6/0.4 GB of velodyne_hits.bin streamed from the tarballs; ~1.2 GB downloaded)
demo: GT mapping on 254 s of NCLT 2012-02-02 -> ROLL localization (FAST_LIO + global matching + TMM + GTSAM fusion) on 182 s of 2012-03-17 -> ATE vs NCLT GT (Python port of matlab/errorDist.m)
run_command: docker build -t osrr/haisenbergpeng__roll:demo . && docker run --rm --name osrr_roll -e ROS_MASTER_URI=http://localhost:11352 -v $PWD/nclt:/data osrr/haisenbergpeng__roll:demo
result: success
result_detail: "47-keyframe GT map from 2012-02-02; cross-session localization on 2012-03-17 (907 poses, 202 m, 1 TMM entry+merge): RMSE 0.242 m, max 0.74 m, 100 % < 1 m, 92.7 % < 0.5 m; [demo] RESULT: PASS"
fixes: Melodic from snapshots.ros.org; GTSAM 4.0.2 from source (cmake 3.10, no -S/-B); message-only livox_ros_driver stand-in for FAST_LIO fork; create FAST_LIO Log/ dir; headless launch copies with path args; wrapper for hard-coded paths in nclt_data2bag_BIN.py + truncated velodyne_hits.bin; poses.txt format mismatch between mapOptimizationGT (9 cols) and localization loader (8 cols); stop map node with rosnode kill so the keyframe save is not cut by roslaunch SIGTERM
image_size: 2.96 GB
build_minutes: 6
work_minutes: 75
date: "2026-12-04"
---

## Summary

ROLL (LOAM-style global matching against a prior keyframe map + temporary mapping + GTSAM fusion
with the authors' FAST_LIO fork) builds unchanged on ROS Melodic and runs end-to-end on NCLT. The
demo builds a ground-truth keyframe map from the first 254 s of session 2012-02-02 and localizes
the first 182 s of session 2012-03-17 in it (cross-session, as in the paper), then computes the
paper's ATE metrics with a Python port of `matlab/errorDist.m`: RMSE 0.24 m, 100 % of poses within
1 m. Only a short slice of each session is used because the NCLT bucket is slow and the full
velodyne tarballs are 18-22 GB each.

## Repository

- catkin package `roll`: `scanRegistration` (LOAM features from FAST_LIO's deskewed
  `cloud_registered_body`), `mapOptmization` (localization/mapping, TMM, map merge, saving),
  `mapOptimizationGT` (map building from NCLT GT), `globalOpt` (GTSAM fusion).
- Depends on the authors' FAST_LIO fork (separate repo, `mapping_nclt.launch`), which depends on
  `livox_ros_driver` messages.
- `scripts/nclt_data2bag_BIN.py` (Python 2) converts raw NCLT to a rosbag; `matlab/*.m` evaluate.
- No Docker files, no sample data; all config paths are the authors' `/mnt/sdb/...`.

## Steps

1. Read README/launch/config/source. Chose Melodic (Ubuntu 18.04) over Noetic: the code includes
   `<opencv/cv.h>` (gone in OpenCV 4), the FAST_LIO fork embeds a Python-2 `matplotlibcpp.h`, and
   the converter is Python 2. Melodic apt works via `snapshots.ros.org/melodic/final` (already set
   in the official image).
2. Dockerfile: apt PCL 1.8 / OpenCV 3.2 / Ceres 1.13 / pcl_ros etc.; GTSAM 4.0.2 from source with
   `GTSAM_BUILD_WITH_MARCH_NATIVE=OFF`. First build failed: `CMake Error: The source directory
   "/tmp/gtsam/build" does not exist` (cmake 3.10 has no `-S/-B`) -> mkdir/cd build. FAST_LIO fork
   cloned at 043ce49; `livox_ros_driver` replaced by a message-only package in `docker/`;
   `FAST_LIO/Log` created (it fopen()s debug logs there). catkin_make then succeeded with no
   source changes (build ~6 min total).
3. Data: NCLT site alive (S3 `nclt.perl.engin.umich.edu`) but throughput was 0.2-2 MB/s. The
   velodyne tarball's first member is the time-ordered `velodyne_hits.bin`, so
   `fetch_nclt_sample.sh` streams only the first VEL_MB MB through `tar xz` (truncation ignored),
   plus ms25/ms25_euler/gps_rtk from the sensor tarball and the GT csv (optionally a prefix).
   2012-02-02: 593 MB bin = 254 s; 2012-03-17: 394 MB bin = 182 s.
4. Bag conversion: `make_bag.py` substitutes `record_time`/`root_dir` in a copy of the upstream
   script, ignores the partial last packet (`struct.error`), and clips GT/IMU/GPS to the lidar span.
   ~2.5 min per session, bags 1.5 GB / 1.1 GB.
5. Headless launch copies (no RViz, output dirs as args, `saveKeyframeMap`/`savePose`/`saveLog`
   enabled). Sanity run (map and localize on 2012-02-02): GT mapping ran fine (FAST_LIO and ROLL at
   10 Hz), but localization segfaulted while loading the map:
   `There are in total 58 keyframes ... Couldn't read file .../corner47.pcd` -> exit -11.
   Cause 1: roslaunch's SIGINT escalates to SIGTERM after 15 s, cutting the on-shutdown keyframe
   save. Fix: `rosnode kill` the map node and wait for it to exit before stopping roslaunch.
6. Still `REQUIRED process [roll_mapOptmization-3] has died` at load. Cause 2 (upstream bug):
   `mapOptimizationGT` writes `poses.txt` as `time x y z r p y idx indoor` but the loader in
   `mapOptmization.cpp` reads `x y z r p y idx indoor`, so every field is shifted. Fix in
   `run_demo.sh`: keep `poses_with_time.txt` and strip column 1.
7. Full run: map loaded (47 keyframes), `Initial: 0.0205598 -0.000903048 -1.07018 75.5798 108.841
   -3.31676` (initialGuess for 2012-03-17 from the yaml; GT topic not received within the 3 tries),
   entered temporary mapping at t=0.3 s, merged it back ("map merge takes 10.9 ms"), localized the
   whole slice; evaluation PASS.

## Result

```
mapping pose size: 2522
[demo] GT map: 47 keyframes saved in /data/roll_out/map/keyframes
[demo] converted GT-map poses.txt to the 8-column format expected by the localization node
[demo] ===== localization: roslaunch loc_headless.launch map:=/data/roll_out/map out:=/data/roll_out/loc
Initial: 0.0205598 -0.000903048 -1.07018 75.5798 108.841 -3.31676
At time 0.300276 sec, Entering temporary mapping mode due to poor mapping performace
Average time consumed by mapping is :46.6094 ms
Times of entering TMM is :1
mapping pose size: 907
[demo] ===== evaluation vs NCLT ground truth (2012-03-17)
--- path_mapping.txt
poses: 907, matched to GT: 907, duration: 180.9 s, path length: 202.0 m
RMSE error: 0.242 m
mean error: 0.188 m, max error: 0.741 m
Loc rate: 5.01 Hz
<0.1 m: 35.3 %
<0.2 m: 68.8 %
<0.5 m: 92.7 %
<1.0 m: 100.0 %
--- path_fusion.txt
RMSE error: 0.241 m ... <1.0 m: 100.0 %
--- path_vinsfusion.txt
RMSE error: 0.240 m ... <1.0 m: 100.0 %
[demo] RESULT: PASS (localization RMSE 0.242 m, 100.0 % of poses within 1 m)
```

Errors of 0.2-0.3 m are in the range the paper reports for ROLL on NCLT.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/HaisenbergPeng__ROLL.git
cd HaisenbergPeng__ROLL
docker build --progress=plain -t osrr/haisenbergpeng__roll:demo .
mkdir -p nclt   # any host dir; the demo downloads the slices into it if empty
docker run --rm --name osrr_roll -e ROS_MASTER_URI=http://localhost:11352 \
    -v $PWD/nclt:/data osrr/haisenbergpeng__roll:demo
```
In this replication the data lived in a local `nclt/` directory
(already converted bags are reused; delete `*_bin.bag` to reconvert). Outputs: `/data/roll_out/`
(map keyframes, localization logs, `loc/map_pcd/path_*.txt`, `eval_*.txt`). Total run ~12 min
with existing bags (two real-time bag plays at rate 1.0 plus shutdown/saves).

## Limitations / notes

- Only ~3-4 min of each session is used (download speed; full velodyne tarballs are 18-22 GB),
  so the map covers a small area and only one TMM episode occurs; the long-term (15-month) study of
  the paper was not reproduced. Larger slices: `VEL_MB=...` on download.
- Only the GT-mapping + localization path was run; LIO-based mapping (`mapping_nclt.launch`) was not.
- The initial pose came from `initialGuess` in `params_nclt_loc.yaml`, which is the 2012-03-17 start
  pose; for another `LOC_SESSION` the GT topic must arrive in time or `initialGuess` must be changed.
- The map nodes exit non-zero ("REQUIRED process has died") after `rosnode kill`, after saving;
  harmless.
- CPU-only (no CUDA); GPU not used. Bag files are written as root into the mounted data dir.
- Evaluation is a Python port of `matlab/errorDist.m` (same GT body->IMU offset and 0.05 s matching).
