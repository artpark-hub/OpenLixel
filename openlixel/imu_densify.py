"""High-rate trajectory: IMU integration between the optimised (lidar-rate) poses.

SLAM gives one pose per 100 ms lidar sweep; a handheld scanner turns at a median ~16 deg/s with
jitter well above 10 Hz, so interpolating between those poses mis-places points inside each
sweep (1 mrad = 1 cm at 10 m) and mis-times camera exposures. Here the gyro is integrated
between consecutive optimised poses and the end mismatch is spread linearly over the interval
(equivalent to a per-interval gyro bias), so every segment meets the next optimised pose
exactly. Positions follow a cubic Hermite curve through the poses with finite-difference
velocities (translation errors matter far less than rotation at range).
Output: a Trajectory at the IMU rate, same frame and convention as the input."""
import numpy as np

from .util import Trajectory, log


def densify(traj, imu, max_gap=0.25):
    """traj: optimised Trajectory (body = IMU frame). imu: array [t, gx, gy, gz, ax, ay, az]
    (calibrated, rad/s). Returns a Trajectory at the IMU sample times inside traj's span."""
    from scipy.spatial.transform import Rotation, Slerp
    t_imu, gyr = imu[:, 0], imu[:, 1:4]
    # optimised poses the IMU fully covers (the first/last sweep can start before / end after it)
    ok = (traj.t >= t_imu[0]) & (traj.t <= t_imu[-1])
    traj = Trajectory(traj.t[ok], traj.p[ok], traj.q[ok])
    keep = (t_imu >= traj.t[0]) & (t_imu <= traj.t[-1])
    t, w = t_imu, gyr                                 # integrate over the whole IMU record
    # global gyro integration G(t) (orientation of the body relative to its start), midpoint rule
    dt = np.diff(t)
    w_mid = 0.5 * (w[1:] + w[:-1])
    steps = Rotation.from_rotvec(w_mid * dt[:, None])
    q = np.empty((len(t), 4))
    cur = Rotation.identity()
    q[0] = cur.as_quat()
    for i, s in enumerate(steps):                    # sequential composition (body-frame increments)
        cur = cur * s
        q[i + 1] = cur.as_quat()
    G = Rotation.from_quat(q)
    G_at = Slerp(t, G)
    T = traj.t
    Rk = Rotation.from_quat(traj.q)
    # which optimised interval each IMU sample falls in
    k = np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(T) - 2)
    s = (t - T[k]) / (T[k + 1] - T[k])
    G0, G1 = G_at(T[:-1]), G_at(T[1:])
    rel_end = G0.inv() * G1                          # integrated rotation over each interval
    want = Rk[:-1].inv() * Rk[1:]                    # what the optimised poses say
    err = (rel_end.inv() * want).as_rotvec()         # end mismatch, body frame at interval end
    gap = (T[1:] - T[:-1]) > max_gap                 # IMU dropouts: plain interpolation there
    err[gap] = 0.0
    t, sel = t[keep], keep                            # output samples inside the trajectory span
    k = np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(T) - 2)
    s = (t - T[k]) / (T[k + 1] - T[k])
    rel = G0[k].inv() * G_at(t)                      # rotation since the interval start
    R = Rk[k] * rel * Rotation.from_rotvec(err[k] * s[:, None])
    # positions: cubic Hermite through the poses
    P = traj.p
    V = np.gradient(P, T, axis=0)
    h = (T[k + 1] - T[k])[:, None]
    s1 = s[:, None]
    h00, h10 = 2 * s1 ** 3 - 3 * s1 ** 2 + 1, s1 ** 3 - 2 * s1 ** 2 + s1
    h01, h11 = -2 * s1 ** 3 + 3 * s1 ** 2, s1 ** 3 - s1 ** 2
    p = h00 * P[k] + h10 * h * V[k] + h01 * P[k + 1] + h11 * h * V[k + 1]
    ang = np.degrees(np.linalg.norm(err, axis=1))
    log(f"  IMU-rate trajectory: {len(t):,} poses ({1 / np.median(np.diff(t)):.0f} Hz); gyro vs optimised mismatch "
        f"median {np.median(ang):.3f} deg / interval")
    for gt in np.nonzero(gap)[0][:3]:
        log(f"  (IMU gap at {T[gt]:.2f}s, interpolated)")
    return Trajectory(t, p, R.as_quat())
