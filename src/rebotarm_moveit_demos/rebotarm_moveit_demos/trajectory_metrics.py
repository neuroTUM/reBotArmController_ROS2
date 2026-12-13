"""Smoothness metrics for planned paths and trajectories (planner comparison).

Two separate questions:

* **Path** (geometry only, independent of timing): how straight / how curvy is the sequence of
  positions? Works on any space: joint space (6-D, rad) or the TCP (3-D, m).
  - ``length``      sum of segment lengths
  - ``directness``  straight-line distance start->end divided by the length (1 = straight line)
  - ``turning``     total turning angle along the path [rad] (0 = straight; a 90 deg corner = 1.57)
  - ``max_curvature`` largest turning per unit length [rad per unit]
  The path is resampled at equal arc length first, so the result does not depend on how many
  waypoints the planner happened to return.

* **Trajectory** (positions over time, as the controller executes them): how smooth is the motion?
  Between two points the joint trajectory controller interpolates with a quintic polynomial
  when positions, velocities and accelerations are given (cubic without accelerations). We
  rebuild exactly those polynomials, so jerk is the jerk the controller will command, not a
  coarse finite difference.
  - ``peak_jerk`` / ``rms_jerk``  of the joint-space jerk vector norm [rad/s^3]
  - ``ldlj``  log dimensionless jerk, -ln(T^3 / v_peak^2 * integral |jerk|^2 dt). Dimensionless, so
    motions of different duration and size are comparable. Higher (less negative) = smoother.
  - ``sparc`` spectral arc length of the speed profile (Balasubramanian et al. 2015). Also
    dimensionless; closer to 0 = smoother (a single bell-shaped speed profile is about -1.4).
  - ``boundary_accel``  largest |acceleration| at the first and last point [rad/s^2]: 0 means a
    soft start and stop.

Pure Python + numpy; takes trajectory_msgs/JointTrajectory or plain lists.
"""

from __future__ import annotations

import math

import numpy as np

PATH_SAMPLE = 0.01  # resampling step along the path (rad in joint space, m for the TCP: use 0.002)
JERK_SAMPLES_PER_SEGMENT = 8
SPARC_RATE = 100.0  # Hz, resampling of the speed profile
SPARC_CUTOFF = 10.0  # Hz
SPARC_THRESHOLD = 0.05


# ------------------------------------------------------------------------------------------ path
def resample_path(points, step: float) -> np.ndarray:
    """Points at equal arc length `step` along the polyline (first and last point kept)."""
    p = np.asarray(points, dtype=float)
    if len(p) < 2:
        return p
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0.0:
        return p[:1]
    n = max(2, int(math.ceil(s[-1] / step)) + 1)
    targets = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(targets, s, p[:, j]) for j in range(p.shape[1])], axis=1)


def path_metrics(points, step: float = PATH_SAMPLE) -> dict:
    p = np.asarray(points, dtype=float)
    out = {"length": 0.0, "directness": 1.0, "turning": 0.0, "max_curvature": 0.0}
    if len(p) < 2:
        return out
    length = float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    out["length"] = length
    if length <= 1e-9:
        return out
    out["directness"] = float(np.linalg.norm(p[-1] - p[0]) / length)
    r = resample_path(p, step)
    d = np.diff(r, axis=0)
    norms = np.linalg.norm(d, axis=1)
    keep = norms > 1e-12
    d = d[keep] / norms[keep][:, None]
    if len(d) < 2:
        return out
    cosang = np.clip(np.sum(d[1:] * d[:-1], axis=1), -1.0, 1.0)
    angles = np.arccos(cosang)
    out["turning"] = float(np.sum(angles))
    out["max_curvature"] = float(np.max(angles) / step)
    return out


# ------------------------------------------------------------------------------------ trajectory
def _seconds(stamp) -> float:
    if isinstance(stamp, (int, float)):
        return float(stamp)
    return stamp.sec + stamp.nanosec * 1e-9


def trajectory_arrays(trajectory):
    """(t, q, v, a) arrays from a JointTrajectory; missing v/a are left as None."""
    pts = trajectory.points
    t = np.array([_seconds(p.time_from_start) for p in pts])
    q = np.array([list(p.positions) for p in pts], dtype=float)
    v = np.array([list(p.velocities) for p in pts], dtype=float) if all(p.velocities for p in pts) else None
    a = np.array([list(p.accelerations) for p in pts], dtype=float) if all(p.accelerations for p in pts) else None
    return t, q, v, a


def _segment_polys(q0, v0, a0, q1, v1, a1, h):
    """Quintic coefficients c0..c5 per joint (shape 6 x dof) for one segment of length h."""
    c0, c1, c2 = q0, v0, a0 / 2.0
    dq = q1 - q0 - v0 * h - a0 * h * h / 2.0
    dv = v1 - v0 - a0 * h
    da = a1 - a0
    c3 = (10 * dq - 4 * dv * h + da * h * h / 2.0) / h**3
    c4 = (-15 * dq + 7 * dv * h - da * h * h) / h**4
    c5 = (6 * dq - 3 * dv * h + da * h * h / 2.0) / h**5
    return np.stack([c0, c1, c2, c3, c4, c5])


def sampled_motion(trajectory, samples_per_segment: int = JERK_SAMPLES_PER_SEGMENT):
    """Time, velocity and jerk sampled inside every segment, as the controller interpolates it."""
    t, q, v, a = trajectory_arrays(trajectory)
    if len(t) < 2:
        return None
    if v is None:  # positions only: the controller interpolates linearly
        v = np.gradient(q, t, axis=0)
    if a is None:  # cubic interpolation: zero-mean accelerations are a fair stand-in
        a = np.zeros_like(q)
    ts, vs, js = [], [], []
    for i in range(len(t) - 1):
        h = t[i + 1] - t[i]
        if h <= 1e-9:
            continue
        c = _segment_polys(q[i], v[i], a[i], q[i + 1], v[i + 1], a[i + 1], h)
        tau = np.linspace(0.0, h, samples_per_segment, endpoint=(i == len(t) - 2))
        tt = tau[:, None]
        vel = c[1] + 2 * c[2] * tt + 3 * c[3] * tt**2 + 4 * c[4] * tt**3 + 5 * c[5] * tt**4
        jerk = 6 * c[3] + 24 * c[4] * tt + 60 * c[5] * tt**2
        ts.append(t[i] + tau)
        vs.append(vel)
        js.append(jerk)
    return np.concatenate(ts), np.concatenate(vs), np.concatenate(js), a


def sparc(speed: np.ndarray, rate: float = SPARC_RATE) -> float:
    """Spectral arc length of a uniformly sampled speed profile (closer to 0 = smoother)."""
    if len(speed) < 4 or np.max(speed) <= 1e-12:
        return 0.0
    nfft = int(2 ** (math.ceil(math.log2(len(speed))) + 4))
    freq = np.arange(nfft) * rate / nfft
    mag = np.abs(np.fft.fft(speed, nfft))
    mag = mag / mag.max()
    sel = freq <= SPARC_CUTOFF
    f, m = freq[sel], mag[sel]
    above = np.nonzero(m >= SPARC_THRESHOLD)[0]
    if len(above) == 0:
        return 0.0
    f, m = f[: above[-1] + 1], m[: above[-1] + 1]
    df = np.diff(f) / (f[-1] - f[0]) if f[-1] > f[0] else np.zeros(len(f) - 1)
    return float(-np.sum(np.sqrt(df**2 + np.diff(m) ** 2)))


def trajectory_metrics(trajectory) -> dict:
    out = {"duration": 0.0, "peak_jerk": 0.0, "rms_jerk": 0.0, "ldlj": 0.0, "sparc": 0.0, "boundary_accel": 0.0}
    sampled = sampled_motion(trajectory)
    if sampled is None:
        return out
    ts, vs, js, a = sampled
    duration = float(ts[-1] - ts[0])
    if duration <= 0.0:
        return out
    jn = np.linalg.norm(js, axis=1)
    speed = np.linalg.norm(vs, axis=1)
    jerk_sq = float(np.trapezoid(jn**2, ts)) if hasattr(np, "trapezoid") else float(np.trapz(jn**2, ts))
    out["duration"] = duration
    out["peak_jerk"] = float(jn.max())
    out["rms_jerk"] = math.sqrt(jerk_sq / duration)
    v_peak = float(speed.max())
    if v_peak > 1e-12 and jerk_sq > 0.0:
        out["ldlj"] = -math.log(duration**3 / v_peak**2 * jerk_sq)
    uniform_t = np.arange(ts[0], ts[-1], 1.0 / SPARC_RATE)
    out["sparc"] = sparc(np.interp(uniform_t, ts, speed))
    out["boundary_accel"] = float(max(np.abs(a[0]).max(), np.abs(a[-1]).max()))
    return out


def all_metrics(trajectory, tcp_points=None) -> dict:
    """Flat dict for CSV rows: path_* (joint space), tcp_* (if TCP points given), traj_*."""
    _, q, _, _ = trajectory_arrays(trajectory)
    row = {f"path_{k}": v for k, v in path_metrics(q).items()}
    if tcp_points is not None and len(tcp_points) >= 2:
        row.update({f"tcp_{k}": v for k, v in path_metrics(tcp_points, step=0.002).items()})
    row.update({f"traj_{k}": v for k, v in trajectory_metrics(trajectory).items()})
    return row


# ---------------------------------------------------------------------------------- failures
def failure_type(error_code: int) -> str:
    """MoveIt error code as a readable name ('' for success), e.g. -31 -> 'no_ik_solution'."""
    from moveit_msgs.msg import MoveItErrorCodes

    if error_code == MoveItErrorCodes.SUCCESS:
        return ""
    names = {v: k for k, v in vars(MoveItErrorCodes).items() if k.isupper() and isinstance(v, int)}
    return names.get(error_code, f"code_{error_code}").lower()
