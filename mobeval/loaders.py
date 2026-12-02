"""Dataset loaders -> canonical MobilityDataset."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .data import MobilityDataset

log = logging.getLogger("mobeval.loaders")

def to_unix_seconds(x) -> pd.Series:
    """Resolution-independent datetime -> unix seconds (pandas>=2 may store s/ms/us/ns)."""
    return (pd.to_datetime(x) - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)


GEOLIFE_MODE_MAP = {"walk": "walk", "bike": "bike", "bus": "bus", "car": "car", "taxi": "car",
                    "train": "train", "subway": "train", "railway": "train"}


def _read_table(path):
    p = Path(path)
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def _split_overlap_report(df: pd.DataFrame, shared) -> str:
    """Why do trajectory ids occur in several split files? Two causes look the same from the count
    alone and need opposite fixes, so the error says which one the data show."""
    n_by = df.groupby("split")["traj_id"].nunique()
    sub = df[df["traj_id"].isin(shared)]
    span = sub.groupby(["traj_id", "split"])["t"].agg(["min", "max", "size"]).reset_index()
    a = span[span.split == "train"].set_index("traj_id")
    b = span[span.split != "train"].drop_duplicates("traj_id").set_index("traj_id")
    j = a.join(b, lsuffix="_tr", rsuffix="_ev", how="inner")
    if not len(j):                                      # overlap between val and test only
        j = span.groupby("traj_id").agg(min_tr=("min", "first"), max_tr=("max", "first"), size_tr=("size", "first"),
                                        min_ev=("min", "last"), max_ev=("max", "last"), size_ev=("size", "last"))
    same = (j.min_tr == j.min_ev) & (j.max_tr == j.max_ev) & (j.size_tr == j.size_ev)
    overlap_t = (j.min_tr <= j.max_ev) & (j.min_ev <= j.max_tr)
    dur_h = (df.groupby("traj_id")["t"].agg(lambda x: x.max() - x.min()) / 3600.0)
    ex = j.head(3)
    stamp = lambda v: str(pd.Timestamp(v, unit="s"))
    examples = "; ".join(f"{i}: train {stamp(r.min_tr)}..{stamp(r.max_tr)} ({int(r.size_tr)} pts), "
                         f"other {stamp(r.min_ev)}..{stamp(r.max_ev)} ({int(r.size_ev)} pts)" for i, r in ex.iterrows())
    verdict = ("the SAME trips are in both files (identical time span and point count): the split files are not "
               "disjoint - check that test_path is the held-out file, or set on_split_overlap: drop_from_eval"
               if same.mean() > 0.9 else
               "the ids are REUSED for different trips (their time spans do not overlap): the traj_id column "
               "does not identify a trip on its own - map traj_id to a column that does, or set "
               "on_split_overlap: separate" if overlap_t.mean() < 0.1 else
               "the same trips are split BETWEEN the files (overlapping time spans, different points): the split "
               "was made by point, not by trip - a trajectory must lie in one split")
    return (f"{len(shared):,} trajectories (user + traj_id) occur in more than one split file, of "
            + ", ".join(f"{n:,} in {s}" for s, n in n_by.items())
            + f". Of the shared ones, {same.mean():.0%} have the identical time span and point count in both "
              f"files and {overlap_t.mean():.0%} overlap in time. Diagnosis: {verdict}. "
              f"Trajectory duration: median {dur_h.median():.2f} h, 99th percentile {dur_h.quantile(0.99):.1f} h "
              f"(days rather than hours would mean ids are reused within a file too). Examples - {examples}")


def _resolve_overlap(df: pd.DataFrame, shared) -> pd.DataFrame:
    """on_split_overlap: warn. For each trajectory id found in several split files, every copy outside
    train: dropped if its time span overlaps the training copy's (the same data would be scored after
    being trained on), otherwise kept as a trip of its own, `<split>/<id>` (ids reused for different
    trips, or one trip cut where the files meet - e.g. at midnight). Training ids are never changed, so
    checkpoints trained on these files still match them."""
    sub = df[df["traj_id"].isin(shared)]
    span = sub.groupby(["traj_id", "split"])["t"].agg(["min", "max"])
    tr = span.xs("train", level="split") if "train" in span.index.get_level_values("split") else span.iloc[:0]
    drop, rename = set(), set()
    for (tid, split), r in span.iterrows():
        if split == "train":
            continue
        if tid in tr.index and r["min"] <= tr.at[tid, "max"] and tr.at[tid, "min"] <= r["max"]:
            drop.add((tid, split))
        else:
            rename.add((tid, split))
    key = pd.Series(list(zip(df["traj_id"], df["split"])), index=df.index)
    gone = key.isin(drop)
    moved = key.isin(rename)
    df = df[~gone].copy()
    moved = moved[~gone]
    df.loc[moved, "traj_id"] = df.loc[moved, "split"].astype(str) + "/" + df.loc[moved, "traj_id"]
    log.warning(f"carrying on: {len(rename):,} copies outside train kept as trips of their own (renamed "
                f"<split>/<id>), {len(drop):,} dropped from val/test because they overlap their training copy "
                f"in time ({int(gone.sum()):,} points); training trajectories unchanged. "
                f"Set on_split_overlap: error to stop instead.")
    return df


def from_csv(path: Optional[str] = None, name: Optional[str] = None, time_col: str = "t",
             train_path: Optional[str] = None, test_path: Optional[str] = None, val_path: Optional[str] = None,
             query: Optional[str] = None, clean: Optional[dict] = None, keep_columns=(),
             on_split_overlap: str = "warn", **rename) -> MobilityDataset:
    """CSV/Parquet GPS table(s) -> MobilityDataset.

    path                     one file (mobeval splits it), OR
    train_path / test_path   pre-split files (+ optional val_path); adds a `split` column for
                             EvalConfig(split_by="predefined")
    time_col                 unix seconds or a datetime column. Naive datetimes are kept as local
                             clock time, so time-of-day features refer to local time
    rename                   canonical=original, e.g. user_id="uid", traj_id="trip_id", lon="lng"
    query                    optional pandas query applied before renaming, e.g. "QUALITY >= 2"
    clean                    optional clean_points() arguments, e.g. {max_speed_mps: 70}; {} = defaults
    keep_columns             extra original columns to keep (after renaming)
    on_split_overlap         what to do when a trajectory id (user + traj_id) occurs in more than one
                             split file. "warn" (default) logs what the overlap looks like and carries
                             on, trip by trip (see _resolve_overlap): a val/test copy that overlaps its
                             training copy in time is the same data and is dropped from val/test; one
                             that does not (an id reused, or a trip cut at the files' boundary) is kept
                             under its own id. Training ids never change. "error" stops with the same
                             report. "drop_from_eval": every shared trip is kept in train and removed
                             from val/test. "separate": the ids are merely reused for different trips -
                             every trip gets its split as a prefix (this renames training trips too).
    """
    from .data import clean_points
    files = {"all": path} if path else {k: v for k, v in (("train", train_path), ("val", val_path), ("test", test_path)) if v}
    if not files or (path and (train_path or test_path)):
        raise ValueError("give either `path` or `train_path` + `test_path`")
    if not path and not (train_path and test_path):
        raise ValueError("pre-split data needs both train_path and test_path")
    frames = []
    for split, f in files.items():
        df = _read_table(f)
        if query:
            df = df.query(query)
        if split != "all":
            df = df.assign(split=split)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    mapping = {orig: canon for canon, orig in rename.items()}
    missing = [c for c in list(mapping) + [time_col] if c not in df.columns]
    if missing:
        raise ValueError(f"columns not found: {missing}; available: {list(df.columns)}")
    df = df.rename(columns={**mapping, time_col: "t"})
    if not pd.api.types.is_numeric_dtype(df["t"]):
        df["t"] = to_unix_seconds(df["t"])
    wanted = ["user_id", "traj_id", "t", "lat", "lon"] + [c for c in ("mode", "split") if c in df.columns] + list(keep_columns)
    lacking = [c for c in ("user_id", "traj_id", "lat", "lon") if c not in df.columns]
    if lacking:
        raise ValueError(f"no column mapped to {lacking}; pass e.g. user_id='uid', traj_id='trip_id', lon='lng'")
    df = df[wanted].copy()
    # trajectory ids only need to be unique per user in many datasets: make them globally unique
    df["user_id"] = df["user_id"].astype(str)
    df["traj_id"] = df["user_id"] + ":" + df["traj_id"].astype(str)
    if "split" in df.columns:
        per_traj = df.groupby("traj_id")["split"].nunique()
        if (per_traj > 1).any():
            shared = per_traj.index[per_traj > 1]
            if on_split_overlap == "error":
                raise ValueError(_split_overlap_report(df, shared))
            if on_split_overlap == "warn":
                log.warning(_split_overlap_report(df, shared))
                df = _resolve_overlap(df, shared)
            elif on_split_overlap == "drop_from_eval":
                drop = df["traj_id"].isin(shared) & df["split"].ne("train")
                log.warning(f"{len(shared):,} trajectories occur in more than one split file: removed from "
                            f"val/test ({int(drop.sum()):,} points), kept in train")
                df = df[~drop]
            elif on_split_overlap == "separate":
                log.warning(f"{len(shared):,} trajectory ids occur in more than one split file: treated as "
                            f"different trips (ids prefixed with the split)")
                df["traj_id"] = df["split"].astype(str) + "/" + df["traj_id"]
            else:
                raise ValueError("on_split_overlap must be 'warn', 'error', 'drop_from_eval' or 'separate'")
    if clean is not None:
        df = clean_points(df, **clean)
    return MobilityDataset(df, name or Path(path or train_path).stem)


def load_geolife(root: str, users=None, labelled_only: bool = False,
                 max_speed_mps: Optional[float] = 60.0) -> MobilityDataset:
    """GeoLife 1.3 (root = folder containing Data/). Mode labels from labels.txt are mapped
    to 5 classes (taxi->car, subway/railway->train); unlabelled points get mode=None.
    Implausible jumps (> max_speed_mps) are removed, following UniTraj-style filtering;
    max_speed_mps: null keeps every point, as TrajGPT's trackintel reader does."""
    root = Path(root)
    if (root / "Data").exists():
        root = root / "Data"
    elif not any((d / "Trajectory").exists() for d in root.iterdir() if d.is_dir()):
        nested = sorted(root.glob("*/Data"))          # the zip unpacks to "Geolife Trajectories 1.3/Data"
        if nested:
            root = nested[0]
    frames = []
    for udir in sorted(p for p in root.iterdir() if p.is_dir()):
        if users is not None and udir.name not in set(users):
            continue
        labels = None
        lf = udir / "labels.txt"
        if lf.exists():
            labels = pd.read_csv(lf, sep="\t")
            labels.columns = ["start", "end", "mode"]
            labels["start"] = to_unix_seconds(labels.start)
            labels["end"] = to_unix_seconds(labels.end)
            labels["mode"] = labels["mode"].str.lower().map(GEOLIFE_MODE_MAP)
            labels = labels.dropna().sort_values("start")
        if labelled_only and labels is None:
            continue
        for plt in sorted((udir / "Trajectory").glob("*.plt")):
            d = pd.read_csv(plt, skiprows=6, header=None, usecols=[0, 1, 5, 6], names=["lat", "lon", "date", "time"])
            if d.empty:
                continue
            d["t"] = to_unix_seconds(d.date + " " + d.time)
            d = d.drop(columns=["date", "time"]).sort_values("t")
            d["user_id"], d["traj_id"] = udir.name, f"{udir.name}_{plt.stem}"
            d["mode"] = None
            if labels is not None and len(labels):
                i = np.searchsorted(labels.start.to_numpy(), d.t.to_numpy(), side="right") - 1
                ok = (i >= 0) & (d.t.to_numpy() <= labels.end.to_numpy()[np.clip(i, 0, None)])
                d.loc[ok, "mode"] = labels["mode"].to_numpy()[i[ok]]
            frames.append(d)
    if not frames:
        raise FileNotFoundError(f"no GeoLife trajectories under {root}")
    df = pd.concat(frames, ignore_index=True)
    df = df[df.lat.between(-90, 90) & df.lon.between(-180, 180)]
    # drop points implying impossible speed w.r.t. the previous point of the same trajectory
    if max_speed_mps is not None:
        from .geo import haversine_m
        same = df.traj_id.eq(df.traj_id.shift())
        dist = haversine_m(df.lat.shift(), df.lon.shift(), df.lat, df.lon)
        dt = (df.t - df.t.shift()).clip(lower=1)
        df = df[~(same & (dist / dt > max_speed_mps))]
    if labelled_only:
        df = df[df["mode"].notna() | df.traj_id.isin(df.loc[df["mode"].notna(), "traj_id"].unique())]
    return MobilityDataset(df.reset_index(drop=True), "geolife")


# --------------------------------------------------------------------------- #
# Datasets of the original papers (download instructions: DATASETS.md)
# --------------------------------------------------------------------------- #
def zip_index(path, suffix: str = ".csv") -> list:
    """(name, header_offset, compressed_size, compression) of every member of a zip archive ending in
    `suffix`. Plain tuples, so they can be handed to worker processes: each worker then reads its
    members with `zip_read` from its own file handle, without loading the archive's directory again
    (2.45M entries for WorldTrace) and without extracting anything to disk."""
    import zipfile
    with zipfile.ZipFile(path) as z:
        return [(i.filename, i.header_offset, i.compress_size, i.compress_type) for i in z.infolist()
                if i.filename.endswith(suffix) and not i.is_dir()]


def zip_read(fh, header_offset: int, compress_size: int, compress_type: int) -> bytes:
    """The uncompressed bytes of one zip member, read from an open binary file handle."""
    import struct
    import zlib
    fh.seek(header_offset)
    head = fh.read(30)
    if head[:4] != b"PK\x03\x04":
        raise ValueError(f"no zip local header at offset {header_offset}")
    n_name, n_extra = struct.unpack("<HH", head[26:30])
    fh.seek(header_offset + 30 + n_name + n_extra)
    data = fh.read(compress_size)
    if compress_type == 0:
        return data
    if compress_type == 8:
        return zlib.decompress(data, -15)
    raise ValueError(f"unsupported zip compression method {compress_type}")


WT_COLUMNS = ("latitude", "longitude", "matched_latitude", "matched_longitude")


def read_worldtrace_csv(source) -> dict:
    """One WorldTrace trajectory file (path, bytes or file object) -> arrays: t (unix seconds), raw
    and map-matched coordinates (NaN where a column is absent)."""
    import io
    d = pd.read_csv(io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source)
    out = {"t": to_unix_seconds(d["time"]).to_numpy(np.float64)}
    for c in WT_COLUMNS:
        out[c] = d[c].to_numpy(np.float64) if c in d else np.full(len(d), np.nan)
    return out


def load_worldtrace(root: str, max_trajectories: Optional[int] = None, seed: int = 0, pattern: str = "**/*.csv",
                    use_matched: bool = False) -> MobilityDataset:
    """WorldTrace (huggingface.co/datasets/OpenTrace/WorldTrace, ODbL), UniTraj's pre-training data.

    `root` is one of:
      * a subset file written by tools/worldtrace_subset.py (.npz) - the practical way: the download
        is ONE archive (Trajectory.zip, 27 GB, 2.45M files), and the tool samples trajectories
        straight out of it into a single file, with nothing unzipped;
      * Trajectory.zip itself: `max_trajectories` members are read directly from the archive (single
        process; fine for a few thousand, use the tool for more);
      * a folder of extracted per-trajectory CSV files (columns `time`, `latitude`, `longitude`, ...);
      * a pickle in UniTraj's own format (a DataFrame with a `time` series and a `trajectory` array
        of (lat, lon) per row, like data/worldtrace_sample.pkl).
    use_matched: read the map-matched coordinates (what UniTraj's released sample appears to hold)
    instead of the raw GPS ones. There are no users: each trajectory is its own user. The paper's
    curated subset is not public; `max_trajectories` draws a random one."""
    p = Path(root)
    rng = np.random.default_rng(seed)
    lat_c, lon_c = ("matched_latitude", "matched_longitude") if use_matched else ("latitude", "longitude")
    frames = []
    if p.is_file() and p.suffix == ".npz":
        z = np.load(p, allow_pickle=False)
        length = z["length"].astype(np.int64)
        idx = np.arange(len(length))
        if max_trajectories and len(idx) > max_trajectories:
            idx = np.sort(rng.choice(idx, max_trajectories, replace=False))
        end = np.cumsum(length)
        rows = np.concatenate([np.arange(end[i] - length[i], end[i]) for i in idx]) if len(idx) < len(length) else slice(None)
        names = np.array([Path(n).stem for n in z["names"]])
        df = pd.DataFrame({"t": z["t"][rows], "lat": z[lat_c][rows], "lon": z[lon_c][rows],
                           "traj_id": np.repeat(names[idx], length[idx])})
        frames.append(df)
    elif p.is_file() and p.suffix == ".zip":
        members = zip_index(p)
        if not members:
            raise FileNotFoundError(f"no .csv members in {p}")
        if max_trajectories and len(members) > max_trajectories:
            members = [members[i] for i in np.sort(rng.choice(len(members), max_trajectories, replace=False))]
        elif len(members) > 50_000:
            log.warning(f"reading all {len(members):,} trajectories of {p.name} in one process; set "
                        f"max_trajectories, or build a subset file with tools/worldtrace_subset.py")
        with open(p, "rb") as fh:
            for name, off, size, method in members:
                d = read_worldtrace_csv(zip_read(fh, off, size, method))
                frames.append(pd.DataFrame({"t": d["t"], "lat": d[lat_c], "lon": d[lon_c], "traj_id": Path(name).stem}))
    elif p.is_file() and p.suffix in (".pkl", ".pickle"):
        df = pd.read_pickle(p)
        idx = np.arange(len(df))
        if max_trajectories and len(idx) > max_trajectories:
            idx = np.sort(rng.choice(idx, max_trajectories, replace=False))
        for i in idx:
            r = df.iloc[i]
            xy = np.asarray(r["trajectory"], float)
            frames.append(pd.DataFrame({"t": to_unix_seconds(pd.Series(r["time"]).to_numpy()),
                                        "lat": xy[:, 0], "lon": xy[:, 1], "traj_id": f"wt{i}"}))
    else:
        files = sorted(p.glob(pattern))
        if not files:
            raise FileNotFoundError(f"no WorldTrace CSV files matching {pattern} under {root}")
        if max_trajectories and len(files) > max_trajectories:
            files = [files[i] for i in np.sort(rng.choice(len(files), max_trajectories, replace=False))]
        for f in files:
            d = pd.read_csv(f, usecols=["time", lat_c, lon_c])
            frames.append(pd.DataFrame({"t": to_unix_seconds(d["time"]), "lat": d[lat_c], "lon": d[lon_c],
                                        "traj_id": f.stem}))
    df = pd.concat(frames, ignore_index=True).dropna(subset=["lat", "lon", "t"])
    df["user_id"] = df["traj_id"]
    return MobilityDataset(df, "worldtrace")


def load_porto(path: str, max_trajectories: Optional[int] = None, seed: int = 0, step_s: float = 15.0,
               drop_missing: bool = True) -> MobilityDataset:
    """Porto taxi trips (Kaggle 'pkdd-15-predict-taxi-service-trajectory-i', train.csv), one of
    TransferTraj's datasets. POLYLINE is a JSON list of [lon, lat] every 15 s from TIMESTAMP;
    trips flagged MISSING_DATA are dropped. user_id = TAXI_ID, traj_id = TRIP_ID."""
    import json
    df = pd.read_csv(path, usecols=["TRIP_ID", "TAXI_ID", "TIMESTAMP", "MISSING_DATA", "POLYLINE"])
    if drop_missing:
        df = df[~df.MISSING_DATA.astype(str).str.lower().eq("true")]
    if max_trajectories and len(df) > max_trajectories:
        df = df.sample(max_trajectories, random_state=seed)
    rows = []
    for trip, taxi, t0, poly in df[["TRIP_ID", "TAXI_ID", "TIMESTAMP", "POLYLINE"]].itertuples(index=False):
        pts = json.loads(poly)
        if not pts:
            continue
        a = np.asarray(pts, float)
        rows.append(pd.DataFrame({"user_id": str(taxi), "traj_id": str(trip), "t": float(t0) + step_s * np.arange(len(a)),
                                  "lon": a[:, 0], "lat": a[:, 1]}))
    return MobilityDataset(pd.concat(rows, ignore_index=True), "porto")


def load_transfertraj_h5(path: str, context_out: Optional[str] = None) -> MobilityDataset:
    """TransferTraj's processed DiDi files (samples/small_chengdu.h5 and the full Chengdu / Xi'an
    releases in the same layout): HDF5 with /trips (trip, seq_i, time, lng, lat, ...), /trip_info
    (trip, driver, ...), /pois (lng, lat, ...) and /road_info (road_lng, road_lat, ...).
    With `context_out`, also writes poi_latlon.npy and road_latlon.npy there, row-aligned with the
    repository's *_poi_embed.npy / *_road_embed.npy, ready for the adapter's `context:` option."""
    with pd.HDFStore(path, "r") as st:
        trips = st["trips"]
        info = st["trip_info"] if "/trip_info" in st.keys() else None
        if context_out:
            out = Path(context_out)
            out.mkdir(parents=True, exist_ok=True)
            if "/pois" in st.keys():
                np.save(out / "poi_latlon.npy", st["pois"][["lat", "lng"]].to_numpy(float))
            if "/road_info" in st.keys():
                np.save(out / "road_latlon.npy", st["road_info"][["road_lat", "road_lng"]].to_numpy(float))
    df = trips.sort_values(["trip", "seq_i"]).rename(columns={"lng": "lon"})
    df["t"] = to_unix_seconds(df["time"])
    driver = info.set_index("trip")["driver"] if info is not None and "driver" in info else None
    df["user_id"] = (df["trip"].map(driver) if driver is not None else df["trip"]).astype(str)
    df["traj_id"] = df["trip"].astype(str)
    return MobilityDataset(df[["user_id", "traj_id", "t", "lat", "lon"]], Path(path).stem)


def prepare(ds: MobilityDataset, min_interval_s: Optional[float] = None, every_nth: Optional[int] = None,
            min_traj_points: Optional[int] = None, max_traj_points: Optional[int] = None,
            time_from: Optional[str] = None, time_to: Optional[str] = None,
            min_user_trajectories: Optional[int] = None, bbox: Optional[Sequence[float]] = None) -> MobilityDataset:
    """Per-dataset preprocessing steps the papers describe, applied after loading (order as listed):

    time_from / time_to    keep points in [time_from, time_to] (e.g. TrajGPT: GeoLife 2007-2008)
    every_nth              keep every n-th point of each trajectory (TransferTraj's "three-hop
                           resampling" of the DiDi data: every_nth: 3)
    min_interval_s         keep a point only if at least this long after the last kept one
                           (UniTraj's evaluation data at 3 s: min_interval_s: 3)
    min/max_traj_points    drop trajectories outside this length (TransferTraj: 5..120)
    min_user_trajectories  drop users with fewer trajectories
    bbox                   [lat_min, lat_max, lon_min, lon_max]: keep only trajectories lying ENTIRELY
                           inside (OmniTraj: "filtered out trajectories recorded outside urban areas").
                           Applied first."""
    p = ds.points
    if bbox is not None:
        la0, la1, lo0, lo1 = bbox
        inside = p.lat.between(la0, la1) & p.lon.between(lo0, lo1)
        p = p[inside.groupby(p.traj_id).transform("all")]
    if time_from is not None:
        p = p[p.t >= to_unix_seconds(pd.Series([time_from])).iloc[0]]
    if time_to is not None:
        p = p[p.t <= to_unix_seconds(pd.Series([time_to])).iloc[0]]
    p = p.sort_values(["traj_id", "t"], kind="stable")
    if every_nth and every_nth > 1:
        p = p[p.groupby("traj_id").cumcount() % int(every_nth) == 0]
    if min_interval_s:
        keep = np.zeros(len(p), bool)
        tt, tid = p.t.to_numpy(), p.traj_id.to_numpy()
        last_t, last_id = -np.inf, None
        for i in range(len(p)):
            if tid[i] != last_id or tt[i] - last_t >= min_interval_s:
                keep[i], last_t, last_id = True, tt[i], tid[i]
        p = p[keep]
    if min_traj_points or max_traj_points:
        n = p.groupby("traj_id").t.transform("size")
        p = p[(n >= (min_traj_points or 0)) & (n <= (max_traj_points or np.inf))]
    if min_user_trajectories:
        k = p.groupby("user_id").traj_id.transform("nunique")
        p = p[k >= min_user_trajectories]
    if p.empty:
        raise ValueError("preprocessing removed every point; check the prepare: settings")
    return MobilityDataset(p.reset_index(drop=True), ds.name)
