#!/bin/bash
# Download a small slice of NCLT sessions for the ROLL demo.
#   fetch_nclt_sample.sh <out_dir> [session ...]   (default: 2012-02-02 2012-03-17)
# Per session: ground truth CSV, the IMU/GPS CSVs from the sensor tarball, and only the
# first VEL_MB megabytes of the velodyne tarball (velodyne_hits.bin is its first member and
# is time-ordered, so a prefix of the stream is a valid, shorter recording). GT_MB>0 likewise
# downloads only the first GT_MB MB of the (time-ordered) ground-truth CSV.
# The S3 bucket is slow (0.2-2 MB/s); defaults give ~0.5-0.6 GB per session.
set -euo pipefail
OUT=${1:?out dir}; shift || true
SESSIONS=${@:-"2012-02-02 2012-03-17"}
VEL_MB=${VEL_MB:-250}
GT_MB=${GT_MB:-20}
B=https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu
mkdir -p "$OUT"
for s in $SESSIONS; do
  d="$OUT/$s"; mkdir -p "$d"
  if [ ! -s "$d/groundtruth_$s.csv" ]; then
    if [ "$GT_MB" -gt 0 ]; then
      curl -sSfL -r 0-$((GT_MB*1000000)) "$B/ground_truth/groundtruth_$s.csv" | sed '$d' > "$d/groundtruth_$s.csv"
    else
      curl -sSfL "$B/ground_truth/groundtruth_$s.csv" -o "$d/groundtruth_$s.csv"
    fi
  fi
  if [ ! -s "$d/ms25.csv" ]; then
    curl -sSfL "$B/sensor_data/${s}_sen.tar.gz" | tar xzf - -C "$d" --strip-components=1 \
      --wildcards '*/ms25.csv' '*/ms25_euler.csv' '*/gps_rtk.csv'
  fi
  if [ ! -s "$d/velodyne_hits.bin" ]; then
    # truncated stream: tar/gzip complain about unexpected EOF, which is expected
    curl -sSL -r 0-$((VEL_MB*1000000)) "$B/velodyne_data/${s}_vel.tar.gz" \
      | tar xzf - -C "$d" --strip-components=1 2>/dev/null || true
  fi
  ls -la "$d"
done
