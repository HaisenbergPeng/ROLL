#!/usr/bin/env python2
"""Run the upstream scripts/nclt_data2bag_BIN.py on one NCLT session folder without editing it.

  make_bag.py <session_dir> <date> [max_lidar_sec]

The upstream script hard-codes record_time/root_dir at module level; we substitute them in a
copy of its source and call its functions. velodyne_hits.bin may be a truncated prefix (see
fetch_nclt_sample.sh): the partial last packet is ignored, and GT/IMU/GPS messages outside the
time span of the lidar data are dropped so that the bag only covers the lidar slice.
"""
import re, sys, imp, struct

root, date = sys.argv[1], sys.argv[2]
max_sec = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
src = open('/catkin_ws/src/roll/scripts/nclt_data2bag_BIN.py').read()
src = re.sub(r"^record_time = .*$", "record_time = %r" % date, src, flags=re.M)
src = re.sub(r"^root_dir = .*$", "root_dir = %r" % root, src, flags=re.M)
src = src.replace('if __name__ == "__main__":', 'if False:')
mod = imp.new_module('nclt_data2bag_BIN')
exec(compile(src, 'nclt_data2bag_BIN.py', 'exec'), mod.__dict__)  # nosec B102 - runs the repository's own scripts/nclt_data2bag_BIN.py with record_time/root_dir substituted


class _Quiet(object):  # replaces tqdm progress bar (log noise)
    def __init__(self, *a, **k): pass
    def update(self, *a): pass
mod.tqdm = _Quiet


class _Stop(Exception):
    pass


class Window(object):
    """Proxy for the rosbag.Bag: records the lidar time span, clips the other topics to it."""
    def __init__(self, bag):
        self.bag, self.t0, self.t1, self.nscan, self.clip = bag, None, None, 0, False

    def write(self, topic, msg, t=None):
        s = t.to_sec()
        if topic == 'velodyne_points':
            if self.t0 is None:
                self.t0 = s
            if max_sec and s - self.t0 > max_sec:
                raise _Stop()
            self.t1 = s
            self.nscan += 1
            if self.nscan % 200 == 0:
                print('  lidar scans written: %d (%.1f s)' % (self.nscan, s - self.t0))
                sys.stdout.flush()
        elif self.clip and (s < self.t0 - 2.0 or s > self.t1 + 1.0):
            return
        self.bag.write(topic, msg, t=t)


w = Window(mod.bag)
mod.bag = w
print('bag: %s' % mod.bag_name)
f = open(mod.velo_bin_path, 'rb')
try:
    mod.write_vel(f, w)
except (_Stop, struct.error) as e:
    print('  lidar stream ended (%s)' % type(e).__name__)
f.close()
if w.t0 is None:
    sys.exit('no lidar scans converted')
print('lidar: %d scans, %.1f s' % (w.nscan, w.t1 - w.t0))
w.clip = True
mod.write_gt()
mod.write_gps()
mod.write_imu()
w.bag.close()
print('done: %s' % mod.bag_name)
