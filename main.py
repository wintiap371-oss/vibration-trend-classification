"""Vibration trend classification and onset estimation.

Reads every <id>.in (JSON: timestamps, values) from MAKEFUN_INPUT_DIR
(default /input) and writes <id>.out (JSON: label, onset_time) to
MAKEFUN_OUTPUT_DIR (default /output).

Method (from the brief only): inactive floor readings are excluded,
isolated glitches are removed, the series is median-3 smoothed, and
candidate shapes (step/ramp, rising, spike bump) are fit by least
squares in linear space and compared by BIC. Onset is estimated from
the winning shape: crossing of baseline + 2 sigma for steps, a
shape-specific fit for rises, and a fine grid search for spikes.
Rules A/B/C for insufficient_data are applied explicitly.
"""
import json
import math
import os
import statistics

LABELS = {
    "step": "step_stable",
    "rise": "sustained_rise",
    "spike": "spike_recovery",
}


def med(a):
    return statistics.median(a)


def prep(ts, vs):
    """Active readings, glitch cleaning, median-3 smoothing.

    Returns (t, y_log, sm_log, sm_lin): active times, cleaned log values,
    median-3 smoothed log values, median-3 smoothed raw values.
    """
    srt = sorted(vs)
    p90 = srt[min(len(srt) - 1, int(0.9 * len(srt)))]
    thr = max(0.12, 0.05 * p90)
    act = [(t, v) for t, v in zip(ts, vs) if v > thr]
    t = [a[0] for a in act]
    y = [math.log(a[1]) for a in act]
    n = len(y)
    # Remove isolated upward glitches: a reading far above the median of
    # its +-4 neighbours, whose immediate neighbours are both near that
    # median (so genuine multi-reading departures survive).
    yc = list(y)
    for i in range(n):
        nb = y[max(0, i - 4):i] + y[i + 1:i + 5]
        if not nb:
            continue
        m = med(nb)
        if y[i] - m > 0.9:
            ok = True
            for j in (i - 1, i + 1):
                if 0 <= j < n and abs(y[j] - m) > 0.45:
                    ok = False
            if ok:
                yc[i] = m
    raw = [math.exp(v) for v in yc]

    def med3(arr):
        out = []
        for i in range(n):
            lo = max(0, i - 1)
            hi = min(n, i + 2)
            if hi - lo < 3:
                if lo == 0:
                    hi = min(n, 3)
                else:
                    lo = max(0, n - 3)
            out.append(med(arr[lo:hi]))
        return out

    return t, yc, med3(yc), med3(raw)


def sigma_y_of(y):
    """Robust per-reading log-noise from first differences (MAD)."""
    d = [y[i + 1] - y[i] for i in range(len(y) - 1)]
    if not d:
        return 0.1
    m = med(d)
    mad = med([abs(x - m) for x in d])
    return max(1.4826 * mad / math.sqrt(2.0), 0.02)


def ls(t, y, xss):
    """Least squares y = B + sum A_j x_j (0, 1 or 2 regressors)."""
    n = len(t)
    if len(xss) == 0:
        my = sum(y) / n
        return sum((v - my) ** 2 for v in y) or 1e-12, my, []
    if len(xss) == 1:
        x = xss[0]
        sx = sxx = sy = sxy = syy = 0.0
        for xi, yi in zip(x, y):
            sx += xi
            sxx += xi * xi
            sy += yi
            sxy += xi * yi
            syy += yi * yi
        den = n * sxx - sx * sx
        if abs(den) <= 1e-12:
            B = sy / n
            A = [0.0]
        else:
            a = (n * sxy - sx * sy) / den
            B = (sy - a * sx) / n
            A = [a]
        sse = (syy - 2 * B * sy - 2 * A[0] * sxy + n * B * B
               + 2 * A[0] * B * sx + A[0] * A[0] * sxx)
        return max(sse, 1e-12), B, A
    x1, x2 = xss[0], xss[1]
    s1 = s2 = s11 = s22 = s12 = sy = s1y = s2y = syy = 0.0
    for a, b, yi in zip(x1, x2, y):
        s1 += a
        s2 += b
        s11 += a * a
        s22 += b * b
        s12 += a * b
        sy += yi
        s1y += a * yi
        s2y += b * yi
        syy += yi * yi
    M = [[float(n), s1, s2, sy], [s1, s11, s12, s1y], [s2, s12, s22, s2y]]
    for c in range(3):
        piv = max(range(c, 3), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-12:
            return None
        M[c], M[piv] = M[piv], M[c]
        for r in range(c + 1, 3):
            f = M[r][c] / M[c][c]
            for cc in range(c, 4):
                M[r][cc] -= f * M[c][cc]
    coef = [0.0] * 3
    for r in range(2, -1, -1):
        coef[r] = (M[r][3] - sum(M[r][cc] * coef[cc]
                                  for cc in range(r + 1, 3))) / M[r][r]
    B, a1, a2 = coef
    sse = (syy - 2 * B * sy - 2 * a1 * s1y - 2 * a2 * s2y
           + n * B * B + 2 * B * a1 * s1 + 2 * B * a2 * s2
           + a1 * a1 * s11 + 2 * a1 * a2 * s12 + a2 * a2 * s22)
    return max(sse, 1e-12), B, [a1, a2]


def ls_fixedB(t, y, xss, B):
    """Fit y - B = sum A_j x_j (no intercept), A >= 0."""
    k = len(xss)
    n = len(t)
    if k == 1:
        x = xss[0]
        sxx = sxy = 0.0
        for xi, yi in zip(x, y):
            z = yi - B
            sxx += xi * xi
            sxy += xi * z
        if abs(sxx) < 1e-12:
            return None
        a = [sxy / sxx]
    else:
        x1, x2 = xss[0], xss[1]
        s11 = s22 = s12 = s1y = s2y = 0.0
        for a1, a2, yi in zip(x1, x2, y):
            z = yi - B
            s11 += a1 * a1
            s22 += a2 * a2
            s12 += a1 * a2
            s1y += a1 * z
            s2y += a2 * z
        det = s11 * s22 - s12 * s12
        if abs(det) < 1e-12:
            return None
        a = [(s1y * s22 - s2y * s12) / det,
             (s11 * s2y - s12 * s1y) / det]
    if any(v < -1e-9 for v in a):
        return None
    sse = 0.0
    for q in range(n):
        pred = B + sum(a[j] * xss[j][q] for j in range(k))
        sse += (y[q] - pred) ** 2
    return max(sse, 1e-12), a


def bic(n, sse, k):
    return n * math.log(sse / n) + k * math.log(n)


def ramp_x(t, t0, D):
    out = []
    for ti in t:
        if D <= 0:
            out.append(1.0 if ti >= t0 else 0.0)
        else:
            u = (ti - t0) / D
            out.append(0.0 if u <= 0 else (1.0 if u >= 1 else u))
    return out


def spike_x(t, t0, R, F):
    out = []
    for ti in t:
        u = ti - t0
        if u <= 0:
            out.append(0.0)
        elif u < R:
            out.append(u / R)
        elif u < R + F:
            out.append(1.0 - (u - R) / F)
        else:
            out.append(0.0)
    return out


def rise_basis(t, t0, shape, dt=None):
    if shape == "lin":
        return [[max(ti - t0, 0.0) for ti in t]]
    if shape == "quad":
        return [[max(ti - t0, 0.0) ** 2 for ti in t]]
    if shape == "sqrt":
        return [[math.sqrt(max(ti - t0, 0.0)) for ti in t]]
    if shape == "2pc":
        x1, x2 = [], []
        for ti in t:
            x1.append(min(max(ti - t0, 0.0), dt))
            x2.append(max(ti - (t0 + dt), 0.0))
        return [x1, x2]
    raise ValueError(shape)


def fit_shape(t, yy, kind, params, t0):
    if kind == "step":
        xss = [ramp_x(t, t0, params[1])]
    elif kind == "spike":
        xss = [spike_x(t, t0, params[1], params[2])]
    elif kind == "rise":
        xss = rise_basis(t, t0, params[0],
                         params[1] if len(params) > 1 else None)
    else:
        raise ValueError(kind)
    res = ls(t, yy, xss)
    if res is None:
        return None
    sse, B, As = res
    if any(a < -1e-9 for a in As):
        return None
    return res


def slope_test(t, yy, t_from):
    """t-statistic of the slope of yy vs t for t >= t_from."""
    pts = [(ti, vi) for ti, vi in zip(t, yy) if ti >= t_from]
    if len(pts) < 8:
        return 0.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    resid = [y - (my + slope * (x - mx)) for x, y in zip(xs, ys)]
    s2 = sum(r * r for r in resid) / max(n - 2, 1)
    se = math.sqrt(s2 / sxx)
    return slope / se if se > 0 else 0.0


def classify(ts, vs):
    t, y, sm, sml = prep(ts, vs)
    n = len(t)
    # Rules A / B
    if n < 15:
        return "insufficient_data", None
    if t[-1] - t[0] < 14:
        return "insufficient_data", None
    sig = sigma_y_of(y)
    # Thin very long series for the model fits only (counts/screen keep
    # the full series; inputs here are ~100 readings, this is a guard).
    if n > 600:
        stride = -(-n // 400)
        tf = t[::stride]
        smlf = sml[::stride]
    else:
        tf, smlf = t, sml
    nf = len(tf)
    t_end = tf[-1]
    # ---- screen: best split t-stat + window elevation (log space) ----
    pref = [0.0]
    for v in sm:
        pref.append(pref[-1] + v)
    best_split = 0.0
    for k in range(6, n - 6):
        mpre = pref[k] / k
        mpost = (pref[n] - pref[k]) / (n - k)
        d = mpost - mpre
        if d <= 0:
            continue
        se = sig * math.sqrt(1.0 / k + 1.0 / (n - k))
        sc = d / se if se > 0 else 0.0
        if sc > best_split:
            best_split = sc
    base_all = med(sm)
    best_win = 0.0
    for w in (3, 4, 6, 8):
        for i in range(0, n - w + 1):
            m = sum(sm[i:i + w]) / w
            d = m - base_all
            if d <= 0:
                continue
            se = sig / math.sqrt(w)
            sc = d / se if se > 0 else 0.0
            if sc > best_win:
                best_win = sc
    if best_split < 6.0 and best_win < 6.0:
        return "no_change", None
    # ---- rule C: elevated tail only at the very end ----
    B0 = med(sml[:max(10, n // 4)])
    pk = max(sml)
    if pk > 1.3 * B0:
        thr = B0 * (1.0 + max(0.2, 0.35 * (pk - B0) / B0))
        last_base = -1
        for i in range(n):
            if sml[i] <= thr:
                last_base = i
        if last_base >= 0 and last_base < n - 1:
            tail = sml[last_base + 1:]
            if all(v > thr for v in tail) and 2 <= len(tail) <= 5:
                if not any(v > thr for v in sml[:last_base]):
                    if med(tail) > 2.0 * B0:
                        t_last_pre = t[last_base]
                        t_first_el = t[last_base + 1]
                        if t[-1] - (t_last_pre + t_first_el) / 2.0 < 7.0:
                            return "insufficient_data", None
    # ---- return to an earlier high regime -> no_change ----
    late = med(sm[-max(6, n // 10):])
    early = med(sm[:max(6, n // 10)])
    mid = med(sm[n // 3: 2 * n // 3])
    if late - early < 0.15 and mid < early - 0.25 and late - mid > 0.3:
        return "no_change", None
    # ---- model fits in linear space ----
    if nf > 160:
        si = max(1, nf // 120)
        cand_t0 = [tf[i] for i in range(0, nf, si)]
    else:
        cand_t0 = list(tf)
    best = {}       # kind -> (bic, sse, B, As, params, t0)
    best_rise = {}  # shape -> (bic, sse, B, As, params, t0)

    def consider(kind, params, t0):
        res = fit_shape(tf, smlf, kind, params, t0)
        if res is None:
            return
        sse, B, As = res
        if kind == "rise":
            kpar = 5 if params[0] == "2pc" else 4
            b = bic(nf, sse, kpar)
            cur = best_rise.get(params[0])
            if cur is None or b < cur[0]:
                best_rise[params[0]] = (b, sse, B, As, params, t0)
            cur = best.get("rise")
            if cur is None or b < cur[0]:
                best["rise"] = (b, sse, B, As, params, t0)
            return
        k = {"step": 4, "spike": 5}[kind]
        b = bic(nf, sse, k)
        cur = best.get(kind)
        if cur is None or b < cur[0]:
            best[kind] = (b, sse, B, As, params, t0)

    for t0 in cand_t0:
        for D in (0, 3, 6, 10, 15):
            consider("step", ("ramp", D), t0)
        for sh in ("lin", "quad", "sqrt"):
            consider("rise", (sh,), t0)
        for dt in (8, 12, 16, 20, 25, 30, 35, 40, 45, 50, 60):
            if t0 + dt > t_end:
                continue
            consider("rise", ("2pc", dt), t0)
        for R in (1, 4, 8, 15):
            for F in (3, 7, 14, 28):
                consider("spike", ("bump", R, F), t0)
    r0 = ls(tf, smlf, [])
    sse0 = r0[0]
    b0 = bic(nf, sse0, 1)
    if not best:
        return "no_change", None
    # Rise shape selection: linear is the default; switch only if another
    # shape beats it by >10 BIC. A quadratic whose fitted curve is still
    # within baseline + 1 sigma 10 days after its onset has an
    # unidentified onset and is dropped.
    if "rise" in best:
        lin_b = best_rise["lin"][0] if "lin" in best_rise else float("inf")
        quals = {}
        for sh, rec in best_rise.items():
            if sh == "lin":
                continue
            if rec[0] >= lin_b - 10:
                continue
            if sh == "quad":
                bb, ss, BB, AA, pp, tt = rec
                val10 = BB + AA[0] * 100.0
                if val10 < BB + 1.0 * sig * max(BB, 1e-9):
                    continue
            quals[sh] = rec
        if quals:
            k4 = [(rec[0], sh) for sh, rec in quals.items() if sh != "2pc"]
            if "2pc" in quals and k4 and quals["2pc"][0] > min(k4)[0] - 5:
                sh = min(k4)[1]
                best["rise"] = best_rise[sh]
            else:
                sh = min((rec[0], sh) for sh, rec in quals.items())[1]
                best["rise"] = best_rise[sh]
        else:
            if "lin" in best_rise:
                best["rise"] = best_rise["lin"]
            elif best_rise:
                best["rise"] = min(best_rise.values(), key=lambda r: r[0])
            else:
                best.pop("rise", None)
    order = sorted(best.items(), key=lambda kv: kv[1][0])
    if not order:
        return "no_change", None
    kind, (b, sse, B, As, params, t0) = order[0]
    # Step-vs-rise tie-break (only when the winner is step or rise and
    # the BIC gap is small): decide by post-transition slope and by
    # elevation of readings between the linear rise onset and the step.
    if kind in ("step", "rise") and "step" in best and "rise" in best:
        bs, br = best["step"][0], best["rise"][0]
        if abs(bs - br) < 10:
            t0s, Ds = best["step"][5], best["step"][4][1]
            tst = slope_test(tf, smlf, t0s + Ds)
            t_r = (best_rise["lin"][5] if "lin" in best_rise
                   else best["rise"][5])
            B_step = best["step"][2]
            sig_step = sig * max(B_step, 1e-9)
            pts = [v for ti, v in zip(tf, smlf) if t_r <= ti < t0s]
            wt = 0.0
            if len(pts) >= 4 and t0s - t_r >= 5:
                wt = ((sum(pts) / len(pts) - B_step)
                      / (sig_step / math.sqrt(len(pts))))
            if tst > 3.0 or wt > 2.5:
                kind, (b, sse, B, As, params, t0) = "rise", best["rise"]
            else:
                kind, (b, sse, B, As, params, t0) = "step", best["step"]
    # Effect size + significance gate
    sig_lin = sig * max(B, 1e-9)
    if kind == "step":
        eff = As[0]
        n_post = sum(1 for ti in t if ti >= t0)
        n_eff = max(1, min(n - n_post, n_post))
    elif kind == "rise":
        if params[0] == "2pc":
            dt = params[1]
            eff = (As[0] * min(max(t_end - t0, 0.0), dt)
                   + As[1] * max(t_end - (t0 + dt), 0.0))
        else:
            eff = As[0] * rise_basis([t_end], t0, params[0])[0][0]
        n_eff = max(1, sum(1 for ti in t if ti >= t0))
    else:
        eff = As[0]
        R, F = params[1], params[2]
        n_eff = max(1, sum(1 for ti in tf
                           if spike_x([ti], t0, R, F)[0] > 0.5))
    if eff <= 0.15 * max(B, 1e-9) or eff < 5.0 * sig_lin / math.sqrt(n_eff):
        return "no_change", None
    if b > b0 - 20:
        return "no_change", None
    # ---- onset ----
    if kind == "step":
        D = params[1]
        thr_v = B + 2.0 * sig_lin
        if D <= 0 or As[0] <= 0:
            onset = t0
        else:
            frac = min(max((thr_v - B) / As[0], 0.0), 1.0)
            onset = t0 + frac * D
    elif kind == "rise" and params[0] == "2pc":
        # Refit the two-piece rise with the baseline fixed at the low
        # cluster; accelerating -> crossing of baseline + 1 sigma,
        # slowing -> argmin onset of the fixed fit. Hedge with the linear
        # onset when linear is within 15 BIC of the two-piece fit.
        srt = sorted(smlf)
        p30 = srt[int(0.3 * (nf - 1))]
        Bf = med([v for v in smlf if v <= p30])
        sig_f = sig * max(Bf, 1e-9)
        bestf = None
        for t02 in cand_t0:
            for dt2 in (8, 12, 16, 20, 25, 30, 35, 40, 45, 50, 60):
                if t02 + dt2 > t_end:
                    continue
                xss = rise_basis(tf, t02, "2pc", dt2)
                res = ls_fixedB(tf, smlf, xss, Bf)
                if res is None:
                    continue
                if bestf is None or res[0] < bestf[0]:
                    bestf = (res[0], t02, dt2, res[1])
        if bestf is None:
            onset = t0
        else:
            _, t0f, dtf, Af = bestf
            if Af[0] < Af[1]:
                thr_v = Bf + 1.0 * sig_f
                onset = t0f + (thr_v - Bf) / Af[0]
                if onset > t0f + dtf:
                    if Af[1] > 0:
                        onset = (t0f + dtf
                                 + (thr_v - (Bf + Af[0] * dtf)) / Af[1])
                    else:
                        onset = t0f + dtf
            else:
                onset = t0f
            if ("lin" in best_rise
                    and best_rise["lin"][0] - best_rise["2pc"][0] < 15):
                t0lin = best_rise["lin"][5]
                lo_t = max(ts[0], t0lin - 12)
                hi_t = min(ts[-1], t0lin + 12)
                grid = []
                v = lo_t
                while v <= hi_t + 1e-9:
                    grid.append(round(v, 3))
                    v += 0.5
                bb = None
                vals = {}
                for t02 in grid:
                    res = fit_shape(tf, smlf, "rise", ("lin",), t02)
                    if res is None:
                        continue
                    vals[t02] = res[0]
                    if bb is None or res[0] < bb[0]:
                        bb = (res[0], t02)
                if bb is not None:
                    near = [g for g, s2 in vals.items()
                            if s2 <= bb[0] * (1 + 1e-9) + 1e-9]
                    lin_on = ((min(near) + max(near)) / 2.0
                              if near else bb[1])
                    onset = (lin_on + onset) / 2.0
    else:
        # Fine-grid argmin for the winning shape, exact-tie midpoint.
        lo_t = max(ts[0], t0 - 12)
        hi_t = min(ts[-1], t0 + 12)
        grid = []
        v = lo_t
        while v <= hi_t + 1e-9:
            grid.append(round(v, 3))
            v += 0.5
        bb = None
        vals = {}
        for t02 in grid:
            res = fit_shape(tf, smlf, kind, params, t02)
            if res is None:
                continue
            vals[t02] = res[0]
            if bb is None or res[0] < bb[0]:
                bb = (res[0], t02)
        if bb is not None:
            near = [g for g, s2 in vals.items()
                    if s2 <= bb[0] * (1 + 1e-9) + 1e-9]
            onset = (min(near) + max(near)) / 2.0 if near else bb[1]
        else:
            onset = t0
    # Confirmation: enough readings on both sides of onset.
    post = [ti for ti in t if ti >= onset]
    pre = [ti for ti in t if ti < onset]
    if len(post) < 7 or (post and t[-1] - onset < 14):
        return "insufficient_data", None
    if len(pre) < 6:
        return "insufficient_data", None
    onset = min(max(onset, ts[0]), ts[-1])
    return LABELS[kind], onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as f:
                data = json.load(f)
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
