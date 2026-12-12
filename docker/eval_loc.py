#!/usr/bin/env python
"""Python port of matlab/errorDist.m: ATE of a ROLL pose file against NCLT ground truth.

  eval_loc.py <pose_file.txt> <groundtruth_DATE.csv>

pose file rows: utime x y z roll pitch yaw (ROLL's path_*.txt, IMU pose in map frame).
GT is downsampled x10 and converted from body to IMU position (tbi = [-0.11 -0.18 -0.71]),
poses are matched to the nearest GT stamp within 0.05 s, error = |p_roll - p_gt_imu|.
"""
import sys
import numpy as np

pose = np.loadtxt(sys.argv[1], ndmin=2)
gt = np.genfromtxt(sys.argv[2], delimiter=',')
gt = gt[~np.isnan(gt).any(axis=1)][9::10]
tbi = np.array([-0.11, -0.18, -0.71])


def eul2rotm(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


gtp = np.array([eul2rotm(g[4], g[5], g[6]).dot(tbi) + g[1:4] for g in gt])
tg = gt[:, 0] / 1e6
tp = pose[:, 0] / 1e6
idx = np.clip(np.searchsorted(tg, tp), 1, len(tg) - 1)
idx = np.where(np.abs(tg[idx - 1] - tp) < np.abs(tg[idx] - tp), idx - 1, idx)
ok = np.abs(tg[idx] - tp) < 0.05
err = np.linalg.norm(pose[ok, 1:4] - gtp[idx[ok]], axis=1)
n = len(err)
print('poses: %d, matched to GT: %d, duration: %.1f s, path length: %.1f m' % (
    len(pose), n, tp[-1] - tp[0], np.sum(np.linalg.norm(np.diff(pose[:, 1:3], axis=0), axis=1))))
if n == 0:
    print('RMSE error: nan')
    sys.exit(0)
print('RMSE error: %.3f m' % np.sqrt(np.mean(err ** 2)))
print('mean error: %.3f m, max error: %.3f m' % (err.mean(), err.max()))
print('Loc rate: %.2f Hz' % (n / max(tp[-1] - tp[0], 1e-6)))
for th in (0.1, 0.2, 0.5, 1.0):
    print('<%.1f m: %.1f %%' % (th, 100.0 * np.mean(err < th)))
