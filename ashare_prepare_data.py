"""
ashare_prepare_data.py — Build a clean, leakage-free 40-feature A-share L2 dataset
from Hugging Face (venvoo/china-a-share-l2-level2-limit-order-book-tick-data).

Features (40 raw 10-level LOB, FI-2010 interleaved column order):
  [ask_px1, ask_vol1, bid_px1, bid_vol1, ..., ask_px10, ask_vol10, bid_px10, bid_vol10]
Gate features (raw, for VGLOB; window-mean & train-standardized inside ashare_train.py):
  [rel_spread = (ask_px1 - bid_px1) / mid, obi = (bid_vol1 - ask_vol1) / (bid_vol1 + ask_vol1 + 1e-8)]
Labels (FI-2010 smoothed mid-price return, training-set symmetric quantile threshold):
  0 = Up (rel >= alpha), 1 = Stationary (|rel| < alpha), 2 = Down (rel <= -alpha), -1 = invalid
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime

import duckdb
import numpy as np


DEFAULT_REPO = "venvoo/china-a-share-l2-level2-limit-order-book-tick-data"
DEFAULT_SYMBOLS = "300750.SZ,600036.SH,600519.SH,300059.SZ,601318.SH"
DEFAULT_HORIZONS = "5,10,20,50,100"

# Interleaved FI-2010 column order (40 columns)
LOB_COLS_40 = []
for lvl in range(1, 11):
    LOB_COLS_40.extend([f"ask_px{lvl}", f"ask_vol{lvl}", f"bid_px{lvl}", f"bid_vol{lvl}"])
PRICE_COL_IDX = list(range(0, 40, 2))
VOL_COL_IDX = list(range(1, 40, 2))


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _get_hf_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        print("ERROR: HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) is not set.", file=sys.stderr)
        sys.exit(1)
    return token


def resolve_hf_url(repo: str, rel_path: str, token: str, retries: int = 3) -> str:
    """Resolve a Hugging Face dataset file to its presigned redirect URL without logging token/URL."""
    quoted = urllib.parse.quote(rel_path, safe="/")
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{quoted}"
    opener = urllib.request.build_opener(_NoRedirectHandler())
    last_err = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, method="HEAD", headers={"Authorization": f"Bearer {token}"})
        try:
            with opener.open(req, timeout=30) as resp:
                loc = resp.headers.get("Location")
                if loc:
                    return urllib.parse.urljoin(url, loc)
                return resp.geturl()
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308):
                loc = e.headers.get("Location")
                if loc:
                    return urllib.parse.urljoin(url, loc)
            last_err = f"HTTP {e.code} for {rel_path}"
            if e.code in (401, 403, 404):
                raise RuntimeError(f"Failed to resolve {rel_path}: {last_err}") from None
        except Exception as e:
            last_err = f"{type(e).__name__} for {rel_path}"
        if attempt < retries:
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed to resolve {rel_path} after {retries} attempts: {last_err}")


def download_file_from_hf(repo: str, rel_path: str, dst_path: str, token: str) -> None:
    signed_url = resolve_hf_url(repo, rel_path, token)
    tmp_path = dst_path + ".tmp"
    # Plain GET to presigned CDN URL so HF_TOKEN is never forwarded cross-origin
    req = urllib.request.Request(signed_url, method="GET")
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp_path, dst_path)


def select_clean_dates(manifest_path: str, n_days: int, end_date: str) -> list[str]:
    con = duckdb.connect()
    rows = con.execute(
        """
        SELECT date
        FROM read_parquet(?)
        WHERE date <= ?
          AND streams_行情_time_range IS NOT NULL
          AND list_count(streams_行情_time_range) >= 2
          AND streams_行情_time_range[1] <= 93000000
          AND streams_行情_time_range[2] >= 145700000
          AND COALESCE(streams_行情_date0_sentinel_junked, 0) = 0
          AND COALESCE(streams_行情_nul_bytes_stripped, 0) = 0
        ORDER BY date DESC
        LIMIT ?
        """,
        [manifest_path, end_date, n_days],
    ).fetchall()
    con.close()
    dates = sorted(r[0] for r in rows)
    if len(dates) != n_days:
        raise RuntimeError(f"Requested {n_days} clean days <= {end_date}, found only {len(dates)}: {dates}")
    return dates


def time_to_seconds(t_arr: np.ndarray) -> np.ndarray:
    t = t_arr.astype(np.int64)
    return (
        (t // 10000000) * 3600.0
        + ((t // 100000) % 100) * 60.0
        + ((t // 1000) % 100)
        + (t % 1000) / 1000.0
    )


def fetch_day(
    con: duckdb.DuckDBPyConnection,
    repo: str,
    day: str,
    symbols: list[str],
    token: str,
    retries: int = 3,
) -> dict[str, np.ndarray]:
    placeholders = ", ".join(["?"] * len(symbols))
    lob_select = ", ".join(LOB_COLS_40)
    # Direct predicate enables Parquet row-group min/max pruning (~15-20x faster than upper(wind_code))
    sql_fast = f"""
        SELECT upper(wind_code) AS wind_code, date, time, prev_close, {lob_select}
        FROM read_parquet(?)
        WHERE wind_code IN ({placeholders})
          AND (
              (time >= 93000000 AND time <= 113000000)
              OR (time >= 130000000 AND time < 145700000)
          )
    """
    sql_fallback = f"""
        SELECT upper(wind_code) AS wind_code, date, time, prev_close, {lob_select}
        FROM read_parquet(?)
        WHERE upper(wind_code) IN ({placeholders})
          AND (
              (time >= 93000000 AND time <= 113000000)
              OR (time >= 130000000 AND time < 145700000)
          )
    """
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            signed_url = resolve_hf_url(repo, f"{day}/行情.parquet", token)
            res = con.execute(sql_fast, [signed_url] + symbols).fetchnumpy()
            present = set(np.unique(np.asarray(res["wind_code"], dtype=str)).tolist()) if len(res["wind_code"]) else set()
            if len(present) < len(symbols):
                res = con.execute(sql_fallback, [signed_url] + symbols).fetchnumpy()
            return res
        except Exception as e:
            last_err = f"{type(e).__name__}: {str(e).split('?')[0]}"
            if attempt < retries:
                time.sleep(2.5 * attempt)
    raise RuntimeError(f"Failed fetching day {day}: {last_err}")


def split_session_segments(
    x40: np.ndarray,
    prev_close: np.ndarray,
    tm: np.ndarray,
    max_gap_sec: float,
    min_seg_len: int,
):
    """Deduplicate by timestamp (keep last), clean invalid/sentinel rows, and split on invalid rows or time gaps."""
    n_raw = len(tm)
    if n_raw == 0:
        return [], {"raw": 0, "dedup_dropped": 0, "invalid_dropped": 0, "short_seg_dropped_rows": 0}

    # Stable sort ascending by time, then keep last occurrence per timestamp
    order = np.argsort(tm, kind="mergesort")
    tm = tm[order]
    prev_close = prev_close[order]
    x40 = x40[order]

    _, rev_unique_idx = np.unique(tm[::-1], return_index=True)
    keep_idx = np.sort((len(tm) - 1) - rev_unique_idx)
    dedup_dropped = n_raw - len(keep_idx)
    tm = tm[keep_idx]
    prev_close = prev_close[keep_idx]
    x40 = x40[keep_idx]

    # Validity mask (all prices already divided by 1e4)
    finite_ok = np.isfinite(x40).all(axis=1) & np.isfinite(prev_close) & (prev_close > 0)
    ap1, av1, bp1, bv1 = x40[:, 0], x40[:, 1], x40[:, 2], x40[:, 3]
    l1_ok = (ap1 > 0) & (bp1 > 0) & (ap1 > bp1) & (av1 > 0) & (bv1 > 0)

    lo = 0.5 * prev_close
    hi = 1.5 * prev_close
    px_l1_ok = (bp1 >= lo) & (ask_ok := (ap1 <= hi)) & (bp1 < ap1)
    # L2..L10 prices: allow 0 (empty deep level) or within [0.5, 1.5] * prev_close
    l2_10_px = x40[:, PRICE_COL_IDX[2:]]
    px_deep_ok = ((l2_10_px == 0.0) | ((l2_10_px >= lo[:, None]) & (l2_10_px <= hi[:, None]))).all(axis=1)
    vols = x40[:, VOL_COL_IDX]
    vol_ok = ((vols >= 0.0) & (vols <= 1e11)).all(axis=1)

    valid = finite_ok & l1_ok & px_l1_ok & px_deep_ok & vol_ok
    invalid_dropped = int((~valid).sum())

    sec = time_to_seconds(tm)
    segments = []
    short_dropped_rows = 0

    n = len(tm)
    start = None
    for i in range(n):
        if not valid[i]:
            if start is not None:
                if i - start >= min_seg_len:
                    segments.append((x40[start:i], tm[start:i]))
                else:
                    short_dropped_rows += i - start
                start = None
            continue
        if start is None:
            start = i
        elif (sec[i] - sec[i - 1]) > max_gap_sec:
            if i - start >= min_seg_len:
                segments.append((x40[start:i], tm[start:i]))
            else:
                short_dropped_rows += i - start
            start = i
    if start is not None:
        if n - start >= min_seg_len:
            segments.append((x40[start:n], tm[start:n]))
        else:
            short_dropped_rows += n - start

    stats = {
        "raw": int(n_raw),
        "dedup_dropped": int(dedup_dropped),
        "invalid_dropped": int(invalid_dropped),
        "short_seg_dropped_rows": int(short_dropped_rows),
    }
    return segments, stats


def compute_segment_rel_returns(mid: np.ndarray, seq_size: int, k: int):
    """FI-2010 relative mid-price change strictly inside one segment."""
    n = len(mid)
    t_start = max(seq_size - 1, k - 1)
    t_end = n - k  # exclusive; valid t in [t_start, n - k - 1]
    if t_end <= t_start:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    c = np.concatenate([[0.0], np.cumsum(mid, dtype=np.float64)])
    t = np.arange(t_start, t_end, dtype=np.int64)
    m_minus = (c[t + 1] - c[t + 1 - k]) / float(k)
    m_plus = (c[t + 1 + k] - c[t + 1]) / float(k)
    rel = (m_plus - m_minus) / m_minus
    return t, rel


def class_dist(y_arr: np.ndarray) -> dict:
    valid = y_arr[y_arr >= 0]
    n = int(len(valid))
    if n == 0:
        return {"n": 0, "up_pct": 0.0, "stat_pct": 0.0, "down_pct": 0.0, "counts": [0, 0, 0]}
    c0 = int((valid == 0).sum())
    c1 = int((valid == 1).sum())
    c2 = int((valid == 2).sum())
    return {
        "n": n,
        "up_pct": round(100.0 * c0 / n, 2),
        "stat_pct": round(100.0 * c1 / n, 2),
        "down_pct": round(100.0 * c2 / n, 2),
        "counts": [c0, c1, c2],
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare 40-feature A-share L2 dataset from Hugging Face")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--symbols", default=DEFAULT_SYMBOLS)
    parser.add_argument("--n-days", type=int, default=20)
    parser.add_argument("--end-date", default="20261225")
    parser.add_argument("--dates", default="", help="Optional explicit comma-separated YYYYMMDD list")
    parser.add_argument("--train-days", type=int, default=12)
    parser.add_argument("--val-days", type=int, default=3)
    parser.add_argument("--seq-size", type=int, default=100)
    parser.add_argument("--horizons", default=DEFAULT_HORIZONS)
    parser.add_argument("--threshold-mode", choices=["per_stock", "pooled"], default="per_stock")
    parser.add_argument("--max-gap-sec", type=float, default=30.0)
    parser.add_argument("--out", default="data/ashare_5stocks_20d_40f.npz")
    args = parser.parse_args()

    token = _get_hf_token()
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    horizons = [int(h.strip()) for h in args.horizons.split(",") if h.strip()]
    assert len(symbols) >= 1, "At least one symbol is required"
    assert len(horizons) >= 1 and min(horizons) >= 1, "Horizons must be positive integers"

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    prefix = args.out[:-4] if args.out.endswith(".npz") else args.out

    # Step 1: Select clean consecutive trading days
    if args.dates.strip():
        dates = sorted(d.strip() for d in args.dates.split(",") if d.strip())
    else:
        manifest_path = os.path.join(out_dir or ".", "manifests.parquet")
        if not os.path.exists(manifest_path):
            print(f"Downloading manifests.parquet from {args.repo} ...", flush=True)
            download_file_from_hf(args.repo, "manifests.parquet", manifest_path, token)
        dates = select_clean_dates(manifest_path, args.n_days, args.end_date)

    test_days = len(dates) - args.train_days - args.val_days
    assert test_days >= 1, f"Need at least 1 test day, got {len(dates)} total, train={args.train_days}, val={args.val_days}"
    train_dates = set(dates[: args.train_days])
    val_dates = set(dates[args.train_days : args.train_days + args.val_days])
    test_dates = set(dates[args.train_days + args.val_days :])

    print(f"Symbols ({len(symbols)}): {symbols}")
    print(f"Dates ({len(dates)}): {dates[0]} .. {dates[-1]}")
    print(f"Split: train={len(train_dates)}d ({dates[0]}..{dates[args.train_days - 1]}), "
          f"val={len(val_dates)}d ({dates[args.train_days]}..{dates[args.train_days + args.val_days - 1]}), "
          f"test={len(test_dates)}d ({dates[args.train_days + args.val_days]}..{dates[-1]})")
    print(f"Horizons: {horizons} | seq_size={args.seq_size} | threshold_mode={args.threshold_mode}")

    # Step 2: Fetch each day via DuckDB row-group pruning
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs; SET allow_asterisks_in_http_paths = true;")

    min_seg_len = args.seq_size + min(horizons)
    sym_to_idx = {s: i for i, s in enumerate(symbols)}

    seg_x_list = []
    seg_sym_idx = []
    seg_splits = []
    seg_dates = []
    seg_sessions = []  # 0=AM, 1=PM
    daily_stats = {}
    stock_day_rows = {s: {} for s in symbols}

    t_all0 = time.time()
    for di, day in enumerate(dates, 1):
        t0 = time.time()
        split_id = 0 if day in train_dates else (1 if day in val_dates else 2)
        raw = fetch_day(con, args.repo, day, symbols, token)
        wc = np.asarray(raw["wind_code"], dtype=str)
        tm = np.asarray(raw["time"], dtype=np.int64)
        pc = np.asarray(raw["prev_close"], dtype=np.float64) / 1e4
        x_day = np.column_stack([np.asarray(raw[c], dtype=np.float64) for c in LOB_COLS_40])
        x_day[:, PRICE_COL_IDX] /= 1e4

        day_raw = day_dedup = day_inv = day_short = day_kept = day_segs = 0
        for s in symbols:
            m_sym = wc == s
            if not m_sym.any():
                stock_day_rows[s][day] = 0
                print(f"  WARNING: {s} missing on {day}!", flush=True)
                continue
            sym_kept = 0
            for sess_id, sess_mask in [(0, tm <= 113000000), (1, tm >= 130000000)]:
                m = m_sym & sess_mask
                segs, st = split_session_segments(x_day[m], pc[m], tm[m], args.max_gap_sec, min_seg_len)
                day_raw += st["raw"]
                day_dedup += st["dedup_dropped"]
                day_inv += st["invalid_dropped"]
                day_short += st["short_seg_dropped_rows"]
                for x_seg, _ in segs:
                    seg_x_list.append(x_seg)
                    seg_sym_idx.append(sym_to_idx[s])
                    seg_splits.append(split_id)
                    seg_dates.append(int(day))
                    seg_sessions.append(sess_id)
                    sym_kept += len(x_seg)
                    day_segs += 1
            stock_day_rows[s][day] = sym_kept
            day_kept += sym_kept

        daily_stats[day] = {
            "split": ["train", "val", "test"][split_id],
            "raw_rows": day_raw,
            "dedup_dropped": day_dedup,
            "invalid_dropped": day_inv,
            "short_seg_dropped_rows": day_short,
            "kept_rows": day_kept,
            "segments": day_segs,
        }
        print(f"[{di:02d}/{len(dates)}] {day} ({daily_stats[day]['split']:5s}): "
              f"raw={day_raw:,} kept={day_kept:,} inv={day_inv} dedup={day_dedup} short={day_short} "
              f"segs={day_segs} | {time.time() - t0:.2f}s", flush=True)
    con.close()
    print(f"Fetched all {len(dates)} days in {time.time() - t_all0:.2f}s", flush=True)

    # Check if any stock is missing on full trading days
    missing_pairs = [(s, d) for s in symbols for d in dates if stock_day_rows[s].get(d, 0) == 0]
    if missing_pairs:
        print(f"WARNING: missing/empty stock-day pairs: {missing_pairs}", flush=True)

    # Concatenate segments into flat arrays
    seg_lengths = np.array([len(a) for a in seg_x_list], dtype=np.int64)
    seg_starts = np.zeros(len(seg_x_list), dtype=np.int64)
    if len(seg_x_list) > 1:
        seg_starts[1:] = np.cumsum(seg_lengths[:-1])
    seg_sym_idx_arr = np.array(seg_sym_idx, dtype=np.int16)
    seg_splits_arr = np.array(seg_splits, dtype=np.int8)
    seg_dates_arr = np.array(seg_dates, dtype=np.int32)
    X_raw = np.vstack(seg_x_list)  # float64, (N, 40)
    N = X_raw.shape[0]
    S = len(symbols)
    H = len(horizons)

    # Gate features from raw price/volume (before Z-score!)
    ap1 = X_raw[:, 0]
    av1 = X_raw[:, 1]
    bp1 = X_raw[:, 2]
    bv1 = X_raw[:, 3]
    mid_all = 0.5 * (ap1 + bp1)
    rel_spread = (ap1 - bp1) / mid_all
    obi = (bv1 - av1) / (bv1 + av1 + 1e-8)
    G_raw = np.stack([rel_spread, obi], axis=1).astype(np.float32)

    # Step 3: Per-stock Z-score using ONLY train segments (split == 0)
    z_mean = np.zeros((S, 40), dtype=np.float64)
    z_std = np.ones((S, 40), dtype=np.float64)
    X_norm = np.empty((N, 40), dtype=np.float32)

    row_sym = np.repeat(seg_sym_idx_arr, seg_lengths)
    row_split = np.repeat(seg_splits_arr, seg_lengths)
    for si, s in enumerate(symbols):
        tr_mask = (row_sym == si) & (row_split == 0)
        all_mask = row_sym == si
        n_tr = int(tr_mask.sum())
        if n_tr == 0:
            raise RuntimeError(f"Stock {s} has 0 training rows!")
        mu = X_raw[tr_mask].mean(axis=0)
        sd = X_raw[tr_mask].std(axis=0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        z_mean[si] = mu
        z_std[si] = sd
        X_norm[all_mask] = ((X_raw[all_mask] - mu) / sd).astype(np.float32)

    assert np.isfinite(X_norm).all(), "Non-finite values found in X_norm!"
    assert np.isfinite(G_raw).all(), "Non-finite values found in G_raw!"

    # Step 4: Training-set symmetric quantile thresholds & FI-2010 labels
    seg_rels = {}  # (seg_i, hi) -> (t_local, rel)
    train_rel_by_sh = {(si, hi): [] for si in range(S) for hi in range(H)}
    train_rel_pooled = {hi: [] for hi in range(H)}

    for seg_i in range(len(seg_lengths)):
        st = int(seg_starts[seg_i])
        ln = int(seg_lengths[seg_i])
        mid_seg = mid_all[st : st + ln]
        si = int(seg_sym_idx_arr[seg_i])
        sp = int(seg_splits_arr[seg_i])
        for hi, k in enumerate(horizons):
            t_loc, rel = compute_segment_rel_returns(mid_seg, args.seq_size, k)
            seg_rels[(seg_i, hi)] = (t_loc, rel)
            if sp == 0 and len(rel) > 0:
                train_rel_by_sh[(si, hi)].append(rel)
                train_rel_pooled[hi].append(rel)

    alphas = np.zeros((S, H), dtype=np.float64)
    for hi, k in enumerate(horizons):
        if args.threshold_mode == "pooled":
            arr = np.concatenate(train_rel_pooled[hi])
            a = max(float(np.quantile(np.abs(arr), 1.0 / 3.0)), 1e-12)
            alphas[:, hi] = a
        else:
            for si in range(S):
                arr = np.concatenate(train_rel_by_sh[(si, hi)])
                alphas[si, hi] = max(float(np.quantile(np.abs(arr), 1.0 / 3.0)), 1e-12)

    Y = np.full((N, H), -1, dtype=np.int8)
    for seg_i in range(len(seg_lengths)):
        st = int(seg_starts[seg_i])
        si = int(seg_sym_idx_arr[seg_i])
        for hi in range(H):
            t_loc, rel = seg_rels[(seg_i, hi)]
            if len(rel) == 0:
                continue
            a = alphas[si, hi]
            lbl = np.ones(len(rel), dtype=np.int8)  # 1 = Stationary
            lbl[rel >= a] = 0                       # 0 = Up
            lbl[rel <= -a] = 2                      # 2 = Down
            Y[st + t_loc, hi] = lbl

    # Build summary stats
    label_summary = {}
    print("\n=== QUANTILE THRESHOLDS (bps) & CLASS DISTRIBUTIONS ===")
    for hi, k in enumerate(horizons):
        alpha_bps = {symbols[si]: round(alphas[si, hi] * 1e4, 3) for si in range(S)}
        split_dists = {}
        for sp_id, sp_name in [(0, "train"), (1, "val"), (2, "test")]:
            sp_mask = row_split == sp_id
            split_dists[sp_name] = class_dist(Y[sp_mask, hi])
        per_stock_dists = {}
        for si, s in enumerate(symbols):
            per_stock_dists[s] = {
                sp_name: class_dist(Y[(row_sym == si) & (row_split == sp_id), hi])
                for sp_id, sp_name in [(0, "train"), (1, "val"), (2, "test")]
            }
        label_summary[f"k={k}"] = {
            "k": k,
            "alpha_bps": alpha_bps,
            "pooled": split_dists,
            "per_stock": per_stock_dists,
        }
        print(f"k={k:3d} (~{k*3:3d}s) | alpha(bps)={alpha_bps}")
        for sp_name in ["train", "val", "test"]:
            d = split_dists[sp_name]
            print(f"   {sp_name:5s}: Up={d['up_pct']:5.2f}%  Stat={d['stat_pct']:5.2f}%  "
                  f"Down={d['down_pct']:5.2f}%  (n={d['n']:,})")

    # Save .npz
    np.savez_compressed(
        args.out,
        X=X_norm,
        G_raw=G_raw,
        Y=Y,
        seg_starts=seg_starts,
        seg_lengths=seg_lengths,
        seg_splits=seg_splits_arr,
        seg_sym_idx=seg_sym_idx_arr,
        seg_dates=seg_dates_arr,
        horizons=np.array(horizons, dtype=np.int32),
        seq_size=np.array(args.seq_size, dtype=np.int32),
        symbols=np.array(symbols),
        dates=np.array(dates),
        z_mean=z_mean.astype(np.float32),
        z_std=z_std.astype(np.float32),
        alphas=alphas,
    )

    meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "repo": args.repo,
        "symbols": symbols,
        "dates": dates,
        "split_dates": {
            "train": sorted(train_dates),
            "val": sorted(val_dates),
            "test": sorted(test_dates),
        },
        "seq_size": args.seq_size,
        "horizons": horizons,
        "threshold_mode": args.threshold_mode,
        "max_gap_sec": args.max_gap_sec,
        "n_features": 40,
        "feature_order": LOB_COLS_40,
        "gate_features": ["rel_spread", "obi"],
        "total_rows": int(N),
        "total_segments": int(len(seg_lengths)),
        "split_rows": {
            "train": int((row_split == 0).sum()),
            "val": int((row_split == 1).sum()),
            "test": int((row_split == 2).sum()),
        },
        "missing_stock_days": missing_pairs,
        "stock_day_kept_rows": stock_day_rows,
        "daily_stats": daily_stats,
        "label_summary": label_summary,
    }
    meta_path = prefix + "_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"\nSaved -> {args.out} ({size_mb:.2f} MB) | {meta_path}")
    print(f"Total rows={N:,}, segments={len(seg_lengths):,}")


if __name__ == "__main__":
    main()
