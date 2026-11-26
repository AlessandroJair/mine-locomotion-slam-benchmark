#!/usr/bin/env python3
"""Trajectory-error metrics for the three-platform comparison."""

import math

import numpy as np

from metrics_io import high_rate_windows, vibration_magnitude


def quat_to_rot(q):
    """(qx, qy, qz, qw) -> 3x3 rotation matrix."""
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array([
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ])


def rot_to_angle(R):
    """Magnitude of the rotation encoded by R, in radians, in [0, pi]."""
    t = (np.trace(R) - 1.0) / 2.0
    return float(np.arccos(np.clip(t, -1.0, 1.0)))


def rpy_to_rot(roll, pitch, yaw):
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def poses_from_rpy(x, y, z, roll, pitch, yaw):
    """Stack of Nx4x4 homogeneous poses from position + RPY arrays."""
    n = len(x)
    T = np.zeros((n, 4, 4))
    T[:, 3, 3] = 1.0
    T[:, 0, 3] = x
    T[:, 1, 3] = y
    T[:, 2, 3] = z
    for i in range(n):
        T[i, :3, :3] = rpy_to_rot(roll[i], pitch[i], yaw[i])
    return T


def umeyama(src, dst, with_scale=False):
    """Rigid transform mapping src onto dst (both Nx3), least squares."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    sc = src - mu_s
    dc = dst - mu_d

    cov = (dc.T @ sc) / len(src)
    U, D, Vt = np.linalg.svd(cov)

    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0

    R = U @ S @ Vt
    if with_scale:
        var_s = (sc ** 2).sum() / len(src)
        s = float(np.trace(np.diag(D) @ S) / var_s) if var_s > 0 else 1.0
    else:
        s = 1.0
    t = mu_d - s * R @ mu_s
    return R, t, s


def heading_offset(T, min_travel_m=1.0):
    """Constant angle between a trajectory's logged yaw and where it travels."""
    d = np.diff(T[:, :2, 3], axis=0)
    step = np.hypot(d[:, 0], d[:, 1])
    if step.sum() < min_travel_m:
        return 0.0
    travel = np.arctan2(d[:, 1], d[:, 0])
    yaw = np.arctan2(T[:-1, 1, 0], T[:-1, 0, 0])
    diff = yaw - travel
    return float(np.arctan2(np.sum(step * np.sin(diff)),
                            np.sum(step * np.cos(diff))))

def correct_body_frame(T, offset_rad):
    """Rotate each pose about its own z so its x axis points along travel."""
    if abs(offset_rad) < 1e-9:
        return T
    c, s = math.cos(-offset_rad), math.sin(-offset_rad)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    out = T.copy()
    out[:, :3, :3] = np.einsum('nij,jk->nik', T[:, :3, :3], Rz)
    return out


def align_origin(T_est, T_gt):
    """Place the estimate at the ground-truth start pose."""
    delta = T_gt[0] @ np.linalg.inv(T_est[0])
    return np.einsum('ij,njk->nik', delta, T_est)


def align_umeyama(T_est, T_gt):
    """Least-squares rigid alignment of the whole trajectory."""
    R, t, _ = umeyama(T_est[:, :3, 3], T_gt[:, :3, 3])
    delta = np.eye(4)
    delta[:3, :3] = R
    delta[:3, 3] = t
    return np.einsum('ij,njk->nik', delta, T_est)


def ate(T_est_aligned, T_gt):
    """Per-sample absolute trajectory error, split into translation/rotation."""
    dt = T_gt[:, :3, 3] - T_est_aligned[:, :3, 3]
    trans = np.linalg.norm(dt, axis=1)
    rot = np.array([rot_to_angle(T_gt[i, :3, :3].T @ T_est_aligned[i, :3, :3])
                    for i in range(len(T_gt))])
    return trans, rot


def _cumulative_distance(T):
    d = np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def rpe(T_est, T_gt, delta_m=1.0):
    """Relative pose error over `delta_m` metres of ground-truth travel."""
    s = _cumulative_distance(T_gt)
    n = len(s)
    if n < 2 or s[-1] < delta_m:
        return np.array([]), np.array([]), 0

    j_of = np.searchsorted(s, s + delta_m, side='left')
    i = np.flatnonzero(j_of < n)
    if not i.size:
        return np.array([]), np.array([]), 0
    trans, rot = relative_error(T_est[i], T_est[j_of[i]], T_gt[i], T_gt[j_of[i]])
    return trans, rot, len(i)


def relative_error(E_i, E_j, G_i, G_j):
    """Residual of the relative motion i->j, estimate against ground truth,"""
    inv = np.linalg.inv
    err = inv(inv(G_i) @ G_j) @ (inv(E_i) @ E_j)
    tr = np.einsum('nii->n', err[:, :3, :3])
    return (np.linalg.norm(err[:, :3, 3], axis=1),
            np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def rmse(a):
    a = np.asarray(a, dtype=float)
    return float(np.sqrt(np.mean(a ** 2))) if a.size else float('nan')


def summarize(trans, rot, prefix):
    """mean / rmse / max for a translation+rotation error pair."""
    out = {}
    if trans.size:
        out[prefix + '_trans_mean'] = float(np.mean(trans))
        out[prefix + '_trans_rmse'] = rmse(trans)
        out[prefix + '_trans_max'] = float(np.max(trans))
    if rot.size:
        out[prefix + '_rot_mean'] = float(np.mean(rot))
        out[prefix + '_rot_rmse'] = rmse(rot)
        out[prefix + '_rot_max'] = float(np.max(rot))
    return out


def _pair_at_estimates(df, hr, col, tau=0.0):
    """One sample per odometry estimate inside the ground-truth time span, with the ground truth at its own instant."""
    idx = _estimate_rows(df, col)
    th = hr['timestamp'].values
    order = np.argsort(th)
    th = th[order]
    t = estimate_times(df, idx) - tau
    inside = (t >= th[0]) & (t <= th[-1])
    idx, t = idx[inside], t[inside]

    def g(k, ang=False):
        v = hr[k].values[order]
        return np.interp(t, th, np.unwrap(v) if ang else v)

    T_gt = poses_from_rpy(g('gt_x'), g('gt_y'), g('gt_z'), g('gt_roll', True),
                          g('gt_pitch', True), g('gt_yaw', True))
    T_est = poses_from_rpy(df['odom_x'].values[idx], df['odom_y'].values[idx],
                           df['odom_z'].values[idx], col('odom_roll')[idx],
                           col('odom_pitch')[idx], col('odom_yaw')[idx])
    return idx, T_est, T_gt


def has_acquisition_stamps(df):
    """Runs recorded with odom_stamp (the odometry header.stamp)."""
    return 'odom_stamp' in df.columns and np.isfinite(df['odom_stamp']).any()


def _estimate_rows(df, col):
    """Row where each new estimate appears."""
    if has_acquisition_stamps(df):
        s = df['odom_stamp'].values
        return np.flatnonzero(np.isfinite(s) & (np.r_[np.nan, s[:-1]] != s))
    o = np.column_stack([df['odom_x'].values, df['odom_y'].values,
                         df['odom_z'].values, col('odom_yaw')])
    return np.flatnonzero(np.r_[True, np.any(np.diff(o, axis=0) != 0, axis=1)])


def estimate_times(df, idx):
    """Instant each estimate refers to: its acquisition stamp."""
    if has_acquisition_stamps(df):
        return df['odom_stamp'].values[idx]
    return df['timestamp'].values[idx]


def _body(T):
    return correct_body_frame(T, heading_offset(T))


LATENCY_GRID_S = np.arange(0.0, 0.2501, 0.01)


def estimate_latency(df, hr, delta_m=1.0):
    """Ground-truth delay that minimises the translational RPE."""
    best = (np.inf, 0.0)
    for tau in LATENCY_GRID_S:
        best = min(best, (rpe_at_delay(df, hr, tau, delta_m)[0], float(tau)))
    return best[1]


def _colfn(df):
    return lambda name, default=0.0: (df[name].values if name in df.columns
                                      else np.full(len(df), default))


def rpe_at_delay(df, hr, tau, delta_m=1.0):
    """(RMSE trans [m/m], RMSE rot [rad/m]) of the per-estimate RPE at delay tau."""
    _, Te, Tg = _pair_at_estimates(df, hr, _colfn(df), tau)
    tr, ro, _ = rpe(_body(Te), _body(Tg), delta_m)
    return rmse(tr), rmse(ro)


def ate_offset_sensitivity(df, hr):
    """Start-aligned ATE (RMSE, m) for each heading correction."""
    _, Te, Tg = _pair_at_estimates(df, hr, _colfn(df))
    d_gt, d_est = heading_offset(Tg), heading_offset(Te)
    G = correct_body_frame(Tg, d_gt)

    def ate_of(E):
        return rmse(ate(align_origin(E, G), G)[0])
    return {'est_offset_deg': float(np.degrees(d_est)),
            'ate_own': ate_of(correct_body_frame(Te, d_est)),
            'ate_gt_offset': ate_of(correct_body_frame(Te, d_gt)),
            'ate_uncorrected': ate_of(Te)}


def sweep_increments(df, hr, col, tau):
    """Error of each sweep: the increment between two consecutive estimates."""
    idx, Te, Tg = _pair_at_estimates(df, hr, col, tau)
    Te, Tg = _body(Te), _body(Tg)
    t = estimate_times(df, idx) - tau
    tr, ro = relative_error(Te[:-1], Te[1:], Tg[:-1], Tg[1:])
    dt = np.diff(t)
    ate_t, ate_r = ate(align_origin(Te, Tg), Tg)
    proc = (df['slam_processing_time'].values[idx[1:]]
            if 'slam_processing_time' in df.columns else np.full(len(idx) - 1, np.nan))
    return {'t0': t[:-1], 't1': t[1:], 'trans': tr, 'rot': np.degrees(ro),
            'proc': np.where(proc > 0, proc, np.nan),
            'speed': np.linalg.norm(np.diff(Tg[:, :3, 3], axis=0), axis=1)
            / np.where(dt > 0, dt, np.nan),
            'ate': ate_t[1:], 'ate_prev': ate_t[:-1],
            'ate_rot': np.degrees(ate_r[1:])}


def evaluate(df, rpe_delta_m=1.0, hr=None):
    """Full trajectory evaluation for one run."""
    need = ['gt_x', 'gt_y', 'gt_z', 'odom_x', 'odom_y', 'odom_z']
    if any(c not in df.columns for c in need) or len(df) < 10:
        return None

    def col(name, default=0.0):
        return (df[name].values if name in df.columns
                else np.full(len(df), default))

    T_gt_rows = poses_from_rpy(df['gt_x'].values, df['gt_y'].values,
                               df['gt_z'].values, col('gt_roll'),
                               col('gt_pitch'), col('gt_yaw'))
    if hr is not None:
        idx, T_est, T_gt = _pair_at_estimates(df, hr, col)
        held = np.maximum(np.searchsorted(idx, np.arange(len(df)), side='right') - 1, 0)
    else:
        T_gt = T_gt_rows
        T_est = poses_from_rpy(df['odom_x'].values, df['odom_y'].values,
                               df['odom_z'].values, col('odom_roll'),
                               col('odom_pitch'), col('odom_yaw'))
        held = np.arange(len(df))

    res = {}
    off_gt = heading_offset(T_gt)
    off_est = heading_offset(T_est)
    res['gt_yaw_offset_deg'] = float(np.degrees(off_gt))
    res['est_yaw_offset_deg'] = float(np.degrees(off_est))
    T_gt = correct_body_frame(T_gt, off_gt)
    T_est = correct_body_frame(T_est, off_est)

    T_org = align_origin(T_est, T_gt)
    tr, ro = ate(T_org, T_gt)
    res.update(summarize(tr, ro, 'ate_origin'))
    res['ate_trans_series'] = tr[held]
    res['ate_rot_series'] = ro[held]

    T_um = align_umeyama(T_est, T_gt)
    tr_u, ro_u = ate(T_um, T_gt)
    res.update(summarize(tr_u, ro_u, 'ate_umeyama'))

    rt, rr, npairs = rpe(T_est, T_gt, delta_m=rpe_delta_m)
    res.update(summarize(rt, rr, 'rpe'))
    res['rpe_pairs'] = npairs
    res['rpe_delta_m'] = rpe_delta_m
    rot_series = np.full(len(T_gt), np.nan)
    rot_series[:len(rr)] = np.degrees(rr)
    res['rpe_rot_series'] = rot_series[held]
    trans_series = np.full(len(T_gt), np.nan)
    trans_series[:len(rt)] = rt
    res['rpe_trans_series'] = trans_series[held]

    dist = _cumulative_distance(T_gt_rows)
    res['gt_distance_m'] = float(dist[-1])
    res['distance_series'] = dist
    res['final_drift_m'] = float(np.linalg.norm(
        T_gt[-1, :3, 3] - T_org[-1, :3, 3]))
    res['drift_pct_of_distance'] = (
        100.0 * res['final_drift_m'] / dist[-1] if dist[-1] > 0 else float('nan'))

    if hr is not None:
        res['latency_s'] = (0.0 if has_acquisition_stamps(df)
                            else estimate_latency(df, hr, rpe_delta_m))
        res['sweeps'] = sweep_increments(df, hr, col, res['latency_s'])
        res['sweeps_noshift'] = sweep_increments(df, hr, col, 0.0)

    return res


def pearson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float('nan'), 0
    return float(np.corrcoef(x, y)[0, 1]), len(x)


def partial_correlation(x, y, z):
    """r(x, y | z): the correlation left after removing z from both."""
    r_xy, n = pearson(x, y)
    r_xz, _ = pearson(x, z)
    r_yz, _ = pearson(y, z)
    if not all(np.isfinite(v) for v in (r_xy, r_xz, r_yz)):
        return float('nan'), n
    den = math.sqrt(max(0.0, (1.0 - r_xz ** 2) * (1.0 - r_yz ** 2)))
    if den < 1e-12:
        return float('nan'), n
    return float((r_xy - r_xz * r_yz) / den), n


def bootstrap_ci(x, y, n_boot=2000, alpha=0.05, seed=0, block=1):
    """Percentile bootstrap CI for Pearson r."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 5:
        return float('nan'), float('nan')
    block = int(min(max(block, 1), n))
    k = -(-n // block)
    rng = np.random.default_rng(seed)
    rs = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.integers(0, n - block + 1, k)
        idx = (s[:, None] + np.arange(block)).ravel()[:n]
        xs, ys = x[idx], y[idx]
        if np.std(xs) == 0 or np.std(ys) == 0:
            rs[b] = np.nan
        else:
            rs[b] = np.corrcoef(xs, ys)[0, 1]
    rs = rs[np.isfinite(rs)]
    if rs.size == 0:
        return float('nan'), float('nan')
    return (float(np.percentile(rs, 100 * alpha / 2)),
            float(np.percentile(rs, 100 * (1 - alpha / 2))))


def _nanmean_or_nan(v):
    """Mean of v ignoring NaN; NaN if no sample is left."""
    v = v[np.isfinite(v)]
    return float(np.mean(v)) if v.size else float('nan')


def stability_error_correlation(df, ate_trans, window_s=None, hr=None,
                                ate_rot=None, rpe_rot=None,
                                rpe_trans=None, with_ci=True):
    """Correlate chassis attitude agitation with instantaneous SLAM error."""
    if 'timestamp' not in df.columns or len(df) < 20:
        return None

    t = df['timestamp'].values
    t = t - t[0]
    n = min(len(t), len(ate_trans))
    t = t[:n]
    err = np.asarray(ate_trans[:n], dtype=float)
    err_ro = (np.degrees(np.asarray(ate_rot[:n], dtype=float))
              if ate_rot is not None else np.full(n, np.nan))
    rpe_ro = (np.asarray(rpe_rot[:n], dtype=float)
              if rpe_rot is not None else np.full(n, np.nan))
    rpe_tr = (np.asarray(rpe_trans[:n], dtype=float)
              if rpe_trans is not None else np.full(n, np.nan))
    if 'gt_vx' in df.columns and 'gt_vy' in df.columns:
        vel = np.hypot(df['gt_vx'].values[:n], df['gt_vy'].values[:n])
    else:
        vel = np.full(n, np.nan)
    pitch = (df['gt_pitch'] if 'gt_pitch' in df.columns else df['pitch']).values[:n]
    roll = (df['gt_roll'] if 'gt_roll' in df.columns else df['roll']).values[:n]
    yaw = np.unwrap((df['gt_yaw'] if 'gt_yaw' in df.columns
                     else df['yaw']).values[:n])

    vib_sample = vibration_magnitude(df)[:n]

    hr_win = {}
    if window_s is None:
        window_s = 0.1 if hr is not None else 1.0
    if hr is not None:
        hr_win = high_rate_windows(hr, df['timestamp'].values[0],
                                          window_s)

    edges = np.arange(0.0, t[-1] + window_s, window_s)
    idx = np.digitize(t, edges) - 1

    min_samples = 3 if hr_win else 5

    rows = []
    for k in range(len(edges) - 1):
        m = idx == k
        if m.sum() < min_samples:
            continue
        p, r, e = pitch[m], roll[m], err[m]
        key = round(float(edges[k]), 6)
        if hr_win:
            if key not in hr_win:
                continue
            agit, vib, _n, yaw_std, p_std, r_std = hr_win[key]
        else:
            p_std, r_std = float(np.std(p)), float(np.std(r))
            yaw_std = float(np.std(yaw[m]))
            agit = float(np.hypot(p_std, r_std))
            v = vib_sample[m]
            v = v[np.isfinite(v)]
            vib = float(np.sqrt(np.mean(v ** 2))) if v.size else float('nan')
        rows.append({
            'window_start_s': edges[k],
            'pitch_std_rad': p_std,
            'roll_std_rad': r_std,
            'vibration_rms_m_s2': vib,
            'attitude_agitation_rad': agit,
            'yaw_agitation_rad': yaw_std,
            'pitch_rate_rms_rad_s': float(np.sqrt(np.mean(
                (np.diff(p) / window_s * m.sum()) ** 2))) if m.sum() > 1 else 0.0,
            'ate_mean_m': float(np.mean(e)),
            'ate_growth_m': float(e[-1] - e[0]),
            'ate_rot_mean_deg': float(np.mean(err_ro[m])),
            'rpe_rot_mean_deg_m': _nanmean_or_nan(rpe_ro[m]),
            'rpe_trans_mean_m_m': _nanmean_or_nan(rpe_tr[m]),
            'speed_mean_m_s': _nanmean_or_nan(vel[m]),
        })

    if len(rows) < 5:
        return None
    out = _correlate(rows, ('ate_mean_m', 'ate_growth_m', 'ate_rot_mean_deg',
                            'rpe_rot_mean_deg_m', 'rpe_trans_mean_m_m'), with_ci)
    out['window_s'] = window_s
    return out


BLOCK_S = 5.0


def sweep_error_correlation(sw, hr, group=1, with_ci=True, cmd=None):
    """Agitation against the error of the SAME sweeps (sweep_increments)."""
    t0, t1 = sw['t0'], sw['t1']
    dt = t1 - t0
    th = hr['timestamp'].values
    o = np.argsort(th)
    th = th[o]
    p = np.unwrap(hr['gt_pitch'].values[o])
    r = np.unwrap(hr['gt_roll'].values[o])
    y = np.unwrap(hr['gt_yaw'].values[o])
    if cmd is not None:
        w = np.interp(th, cmd[0], cmd[1])
        yr = y - np.r_[0.0, np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(th))]
    else:
        yr = np.full_like(y, np.nan)
    a2 = vibration_magnitude(hr, 'gt_highrate.csv')[o] ** 2
    fin = np.isfinite(a2)
    csum = {k: np.r_[0.0, np.cumsum(v)] for k, v in (
        ('p', p), ('p2', p * p), ('r', r), ('r2', r * r), ('y', y),
        ('y2', y * y), ('yr', yr), ('yr2', yr * yr),
        ('a2', np.where(fin, a2, 0.0)), ('na', fin * 1.0))}
    i_of = np.searchsorted(th, t0)
    j_of = np.searchsorted(th, t1)
    ok = (dt > 0.05) & (dt < 0.2) & (j_of - i_of > 20)

    runs = np.split(np.arange(len(ok)), np.flatnonzero(np.diff(ok * 1)) + 1)
    groups = [g[k:k + group] for g in runs if ok[g[0]]
              for k in range(0, len(g) - group + 1, group)]
    rows = []
    for g in groups:
        i, j = i_of[g[0]], j_of[g[-1]]
        n = j - i

        def std(k):
            m = (csum[k][j] - csum[k][i]) / n
            return math.sqrt(max((csum[k + '2'][j] - csum[k + '2'][i]) / n - m * m, 0.0))
        na = csum['na'][j] - csum['na'][i]
        rows.append({
            'window_start_s': float(t0[g[0]]),
            'pitch_std_rad': std('p'),
            'roll_std_rad': std('r'),
            'attitude_agitation_rad': math.hypot(std('p'), std('r')),
            'yaw_agitation_rad': std('y'),
            'yaw_resid_agitation_rad': std('yr'),
            'vibration_rms_m_s2': (math.sqrt((csum['a2'][j] - csum['a2'][i]) / na)
                                   if na else float('nan')),
            'sweep_rot_deg': float(sw['rot'][g].sum()),
            'sweep_trans_m': float(sw['trans'][g].sum()),
            'ate_mean_m': float(sw['ate'][g].mean()),
            'ate_growth_m': float(sw['ate'][g[-1]] - sw['ate_prev'][g[0]]),
            'ate_rot_mean_deg': float(sw['ate_rot'][g].mean()),
            'speed_mean_m_s': float(np.nanmean(sw['speed'][g])),
            'proc_time_s': (float(np.nanmean(sw['proc'][g]))
                            if np.isfinite(sw['proc'][g]).any() else float('nan')),
        })
    if len(rows) < 5:
        return None
    win = float(np.median(dt[ok])) * group
    out = _correlate(rows, ('ate_mean_m', 'ate_growth_m', 'ate_rot_mean_deg',
                            'sweep_rot_deg', 'sweep_trans_m'), with_ci,
                     block=max(1, int(round(BLOCK_S / win))))
    out.update(window_s=win, group=group, per_sweep=True)
    return out


def _correlate(rows, responses, with_ci, block=1):
    """r, r|speed, r|other agitation and their CI for each pair."""
    def colof(key):
        return np.array([r.get(key, np.nan) for r in rows], dtype=float)

    out = {'windows': rows, 'n_windows': len(rows), 'block': block}
    vel_w = colof('speed_mean_m_s')
    for pred in ('pitch_std_rad', 'roll_std_rad', 'attitude_agitation_rad',
                 'yaw_agitation_rad', 'yaw_resid_agitation_rad',
                 'vibration_rms_m_s2'):
        for resp in responses:
            r, n_used = pearson(colof(pred), colof(resp))
            out['r_{}__{}'.format(pred, resp)] = r
            out['n_{}__{}'.format(pred, resp)] = n_used
            pr, _ = partial_correlation(colof(pred), colof(resp), vel_w)
            out['pr_{}__{}'.format(pred, resp)] = pr
            other = {'yaw_agitation_rad': 'attitude_agitation_rad',
                    'yaw_resid_agitation_rad': 'attitude_agitation_rad',
                    'attitude_agitation_rad': 'yaw_agitation_rad'}.get(pred)
            if other:
                out['pa_{}__{}'.format(pred, resp)], _ = partial_correlation(
                    colof(pred), colof(resp), colof(other))
            if with_ci:
                lo, hi = bootstrap_ci(colof(pred), colof(resp), block=block)
            else:
                lo = hi = float('nan')
            out['ci_{}__{}'.format(pred, resp)] = (lo, hi)
    return out
