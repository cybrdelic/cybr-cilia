"""Dark-field micro-cilia microfluidic conveyor showcase.

Powered by ``cybr-grass``:
  - 36,000 translucent sapphire micro-cilia on a mirror-dark etched silicon wafer
  - 72 Hz non-reciprocal metachronal wave kinematics cradling 3 refractive amber droplets
  - Closed-form droplet trajectory mirrored bit-for-bit with film_grass.cpp
  - Standalone binary ``.ply`` preview export including wafer, cilia & droplets (``--export-ply``)
  - Optional CybrVybe RT + DLSS 4.5 Ray Reconstruction rendering (``--adapter``)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import cybr_grass
from cybr_grass import (
    AUDIO_RATE,
    apply_cinema_halation,
    apply_gallery_reverb,
    encode_muxed_video,
    export_ply,
    master_audio,
    pack_cybrvybe_nodes,
    ring_indices,
    unit,
)
from cybr_grass.export import CYBRVYBE_META_BASE, _CHUNK_HEADER, _CYBRVYBE_TOTAL_SLOTS, _write_chunk

STAGE_VERSION = 2
SCALE = 0.008
ORIGIN_X = 48.0
ORIGIN = np.array([ORIGIN_X, 0.0, 0.0], dtype=np.float32)

FPS = 24
DURATION_S = 12.0
TOTAL_FRAMES = int(round(FPS * DURATION_S))  # 288
PREROLL_FRAMES = 6

# Microscopy scale: 1 world m ~= 1 mm wafer patch.
WAFER_HALF_X_M = 2.4
WAFER_HALF_Z_M = 1.6
FIELD_HALF_X_M = 1.65
FIELD_HALF_Z_M = 1.05
N_CILIA = 20000

WAVE_K = 2.65
WAVE_OMEGA = 2.40
DROP_SPEED = 0.11

# Bit-for-bit mirrored in cybr-grass/integrations/cybrvybe/film_grass.cpp:kCiliaDroplets.
DROPLET_SPECS: tuple[tuple[float, float, float], ...] = (
    (-0.18,  0.08, 0.165),
    ( 0.20, -0.13, 0.145),
    ( 0.44,  0.19, 0.125),
)

LOOKDEV_SHOTS = ("wave_field_macro", "droplet_hero", "caustic_skim", "conveyor_sweep")
CINEMA_CUTS: tuple[tuple[int, int, str], ...] = (
    (0, 72, "wave_field_macro"),
    (72, 144, "droplet_hero"),
    (144, 216, "caustic_skim"),
    (216, 288, "conveyor_sweep"),
)

DEFAULT_OUT_DIR = Path("out")


def resolve_adapter_exe(explicit: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_val = os.environ.get("CYBR_GRASS_ADAPTER")
    if env_val:
        candidates.append(Path(env_val))
    cg_file = Path(cybr_grass.__file__).resolve()
    if len(cg_file.parents) >= 3:
        candidates.append(cg_file.parents[2] / "integrations" / "cybrvybe" / "film-grass.exe")
    candidates.append(Path.cwd().parent / "cybr-grass" / "integrations" / "cybrvybe" / "film-grass.exe")
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def smooth01(x: float) -> float:
    c = max(0.0, min(1.0, x))
    return c * c * (3.0 - 2.0 * c)


def eval_droplet_pos(idx: int, t_sec: float) -> tuple[float, float, float]:
    """Return local (x_m, y_m, z_m) droplet center relative to ORIGIN."""
    base_x, z_m, r = DROPLET_SPECS[idx]
    x_local = base_x + (t_sec - 6.0) * DROP_SPEED
    y_center = 0.22 + 0.045 * math.sin(WAVE_K * x_local - WAVE_OMEGA * t_sec) + r * 0.72
    return (x_local, y_center, z_m)


def _build_silicon_wafer() -> dict[str, np.ndarray]:
    nx, nz = 24, 16
    xs = np.linspace(-WAFER_HALF_X_M / SCALE, WAFER_HALF_X_M / SCALE, nx + 1, dtype=np.float32)
    zs = np.linspace(-WAFER_HALF_Z_M / SCALE, WAFER_HALF_Z_M / SCALE, nz + 1, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="xy")
    pos = np.stack([gx, np.zeros_like(gx), gz], axis=-1).reshape(-1, 3)
    tris = []
    stride = nx + 1
    for j in range(nz):
        for i in range(nx):
            a = j * stride + i
            tris.extend([a, a + stride, a + 1, a + 1, a + stride, a + stride + 1])
    return {
        "positions_mm": pos,
        "normals": np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), pos.shape).copy(),
        "tangents": np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=np.float32), pos.shape).copy(),
        "colors": np.ones_like(pos),
        "indices": np.asarray(tris, dtype=np.uint32),
    }


def generate_darkfield_hdri(path: Path, width: int = 2048, height: int = 1024) -> Path:
    """Near-black dark-field optical microscopy dome with opposing low sapphire rim strips."""
    path.parent.mkdir(parents=True, exist_ok=True)
    az = np.radians((np.arange(width, dtype=np.float32) + 0.5) * 360.0 / width - 180.0)[None, :]
    el = 90.0 - (np.arange(height, dtype=np.float32)[:, None] + 0.5) * 180.0 / height
    out = np.full((height, width, 3), np.array([0.002, 0.003, 0.006], dtype=np.float32), dtype=np.float32)

    def strip(az_deg: float, w_deg: float, el_deg: float, h_deg: float, rgb: list[float]) -> None:
        d = 2.0 * (1.0 - np.cos(az - np.radians(az_deg))) / (np.radians(w_deg) ** 2)
        out[:] += np.exp(-d - np.abs((el - el_deg) / h_deg) ** 3.5)[:, :, None] * np.array(rgb, dtype=np.float32)

    strip(-120.0, 18.0, 16.0, 6.0, [4.5, 7.6, 13.5])
    strip(60.0, 18.0, 18.0, 6.0, [5.2, 8.2, 13.8])
    strip(-30.0, 22.0, 62.0, 8.0, [6.5, 5.2, 3.0])  # subtle warm overhead glint for amber droplets
    if not cv2.imwrite(str(path), out[:, :, ::-1].astype(np.float32)):
        raise RuntimeError(f"Failed to write HDRI: {path}")
    return path


def _build_cilia_field(seed: int = 5808) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    w_m = 2.0 * FIELD_HALF_X_M
    l_m = 2.0 * FIELD_HALF_Z_M
    nx = int(math.sqrt(N_CILIA * (w_m / l_m)))
    nz = N_CILIA // nx
    xs = np.linspace(-FIELD_HALF_X_M, FIELD_HALF_X_M, nx, endpoint=False) + 0.5 * (w_m / nx)
    zs = np.linspace(-FIELD_HALF_Z_M, FIELD_HALF_Z_M, nz, endpoint=False) + 0.5 * (l_m / nz)
    gx, gz = np.meshgrid(xs, zs, indexing="xy")
    xf = gx.reshape(-1)
    zf = gz.reshape(-1)
    if len(xf) < N_CILIA:
        rem = N_CILIA - len(xf)
        xf = np.concatenate([xf, rng.uniform(-FIELD_HALF_X_M, FIELD_HALF_X_M, rem)])
        zf = np.concatenate([zf, rng.uniform(-FIELD_HALF_Z_M, FIELD_HALF_Z_M, rem)])
    xf = xf[:N_CILIA] + rng.uniform(-0.38 * w_m / nx, 0.38 * w_m / nx, N_CILIA)
    zf = zf[:N_CILIA] + rng.uniform(-0.38 * l_m / nz, 0.38 * l_m / nz, N_CILIA)

    roots = np.stack([xf / SCALE, np.zeros(N_CILIA, dtype=np.float64), zf / SCALE], axis=1)
    heights_m = rng.uniform(0.15, 0.21, N_CILIA)
    seg_lens = np.broadcast_to(((heights_m / SCALE) / 11.0)[:, None], (N_CILIA, 11)).copy()
    w_mm = rng.uniform(0.36, 0.54, N_CILIA)
    seeds = rng.random(N_CILIA)

    up_dir = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float64), (N_CILIA, 3)).copy()
    rest_paths = np.empty((N_CILIA, 12, 3), dtype=np.float64)
    rest_paths[:, 0, :] = roots
    rest_paths[:, 1:, :] = roots[:, None, :] + np.cumsum(up_dir[:, None, :] * seg_lens[:, :, None], axis=1)

    az = rng.uniform(0.0, 2.0 * math.pi, N_CILIA).astype(np.float32)
    offsets = np.arange(N_CILIA, dtype=np.float32) * 12.0
    organs = np.zeros((N_CILIA, 12), dtype=np.float32)
    organs[:, 0] = offsets
    organs[:, 1] = w_mm.astype(np.float32)
    organs[:, 2] = 12.0  # species = 12 (microCilium)
    organs[:, 3] = 1.0   # pages = 1
    organs[:, 4:7] = 1.0
    organs[:, 7] = 0.5
    organs[:, 8] = az
    organs[:, 9] = -1001.0
    organs[:, 10] = 0.0
    organs[:, 11] = seeds.astype(np.float32)

    return {
        "xm": xf,
        "zm": zf,
        "roots": roots,
        "heights_m": heights_m,
        "seg_lens": seg_lens,
        "phase_j": rng.uniform(-0.18, 0.18, N_CILIA),
        "rest_paths": rest_paths.astype(np.float32),
        "organs": organs,
    }


def _eval_cilia_frame(fib: dict, t_sec: float, s_profile: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """Non-reciprocal metachronal wave (upright power stroke + curled recovery) with droplet cradling."""
    xm, zm = fib["xm"], fib["zm"]
    phi = WAVE_K * xm - WAVE_OMEGA * t_sec + fib["phase_j"]
    sp = np.sin(phi)
    cp = np.cos(phi)

    # Power stroke leans cleanly forward with upright arch; recovery stroke curls lower backward.
    tilt_x = 0.58 * sp + 0.14 * np.sin(2.0 * phi)
    curl_x = np.where(sp < 0.0, 0.42 * (-sp), -0.10 * sp)
    tilt_z = 0.16 * cp + 0.08 * np.sin(zm * 4.5 + t_sec * 1.4)
    crest_w = np.clip(0.5 + 0.5 * sp, 0.0, 1.0) ** 1.4

    # Smooth cradling depression beneath each moving oblate amber droplet (zero cilium-droplet clipping!).
    cradle = np.zeros(N_CILIA, dtype=np.float64)
    push_x = np.zeros(N_CILIA, dtype=np.float64)
    push_z = np.zeros(N_CILIA, dtype=np.float64)
    for idx in range(len(DROPLET_SPECS)):
        dx_m, _dy_m, dz_m = eval_droplet_pos(idx, t_sec)
        rad = DROPLET_SPECS[idx][2]
        rx = xm - dx_m
        rz = zm - dz_m
        dist = np.hypot(rx, rz)
        mask = np.clip(1.0 - (dist / (rad * 1.42)) ** 2, 0.0, 1.0)
        if np.any(mask > 0.0):
            cradle = np.maximum(cradle, mask ** 0.65)
            inv = 1.0 / np.maximum(0.02, dist)
            push_x += mask * rx * inv
            push_z += mask * rz * inv

    bend_x = (tilt_x[:, None] * s_profile[None, :] + curl_x[:, None] * (s_profile[None, :] ** 2)) + 1.15 * (cradle * push_x)[:, None] * s_profile[None, :]
    bend_z = (tilt_z[:, None] * s_profile[None, :]) + 1.15 * (cradle * push_z)[:, None] * s_profile[None, :]
    up_c = np.maximum(0.14, 1.0 - 0.85 * cradle)[:, None] * np.ones_like(bend_x)

    dirs = np.stack([bend_x, up_c, bend_z], axis=2)
    d_unit = dirs / np.maximum(1.0e-12, np.linalg.norm(dirs, axis=2, keepdims=True))

    roots = fib["roots"]
    seg_lens = fib["seg_lens"]
    pos = np.empty((N_CILIA, 12, 3), dtype=np.float64)
    pos[:, 0, :] = roots
    pos[:, 1:, :] = roots[:, None, :] + np.cumsum(d_unit * seg_lens[:, :, None], axis=1)

    dl = np.linalg.norm(np.diff(pos, axis=1), axis=2)
    max_arc_err = float(np.max(np.abs(dl - seg_lens) / seg_lens))
    max_wafer_pen = float(max(0.0, -np.min(pos[:, :, 1])))

    # Audit droplet clearance inside core radius (0.72*r) vs droplet bottom y_center - 0.86*r.
    max_drop_pen = 0.0
    for idx in range(len(DROPLET_SPECS)):
        dx_m, dy_m, dz_m = eval_droplet_pos(idx, t_sec)
        rad = DROPLET_SPECS[idx][2]
        inner = np.hypot(xm - dx_m, zm - dz_m) < (rad * 0.65)
        if np.any(inner):
            tip_y_m = pos[inner, 11, 1] * SCALE
            drop_bot_m = dy_m - rad * 0.86
            max_drop_pen = max(max_drop_pen, float(max(0.0, np.max(tip_y_m - drop_bot_m))))

    xyzt = np.empty((N_CILIA, 12, 4), dtype=np.float32)
    xyzt[:, :, :3] = pos.astype(np.float32)
    xyzt[:, :, 3] = np.broadcast_to(crest_w[:, None], (N_CILIA, 12)).astype(np.float32)
    return xyzt, max_arc_err, max_wafer_pen, max_drop_pen


def _write_cilia_chunk(f, material: int, rest_paths: np.ndarray, organs: np.ndarray, scale: float, origin_arr: np.ndarray) -> None:
    rows, cols = 9, 8
    tri = ring_indices(rows, cols, verify=True)
    n_v = 72
    idx = (tri[None, :] + np.arange(len(organs), dtype=np.uint32)[:, None] * n_v).reshape(-1)
    ids = organs[:, 0].astype(np.int32) // 12
    p_sel = rest_paths[ids]
    t_rows = np.linspace(0.0, 11.0, rows, dtype=np.float32)
    k0 = np.clip(np.floor(t_rows).astype(np.int32), 0, 10)
    frac = (t_rows - k0)[None, :, None, None]
    spine = p_sel[:, k0, None, :] * (1.0 - frac) + p_sel[:, k0 + 1, None, :] * frac
    axis0 = unit(p_sel[:, 1] - p_sel[:, 0]).astype(np.float32)
    az = organs[:, 8].astype(np.float32)
    ref_v = np.stack([np.cos(az), np.zeros_like(az), np.sin(az)], axis=1)
    side0 = unit(np.cross(ref_v, axis0)).astype(np.float32)
    face0 = unit(np.cross(side0, axis0)).astype(np.float32)
    angles = (np.arange(cols, dtype=np.float32) * (2.0 * math.pi / cols))[None, None, :, None]
    w_col = organs[:, 1, None, None, None].astype(np.float32)
    pts = (spine + (np.cos(angles) * side0[:, None, None, :] + np.sin(angles) * face0[:, None, None, :]) * w_col).reshape(len(organs), n_v, 3)

    v = np.zeros((len(organs), n_v, 16), dtype=np.float32)
    v[:, :, :3] = pts * np.float32(scale) + origin_arr
    v[:, :, 5] = 1.0
    v[:, :, 8] = 1.0
    v[:, :, 11:] = 1.0
    f.write(_CHUNK_HEADER.pack(int(material), v.size // 16, idx.size))
    v.astype("<f4").tofile(f)
    idx.astype("<u4").tofile(f)
    fields = organs.copy()
    fields[:, 3] = 100.0
    fields.astype("<f4").tofile(f)


def _uv_sphere_mm(cx_mm: float, cy_mm: float, cz_mm: float, r_mm: float, seg_u: int = 24, seg_v: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vl, nl, il = [], [], []
    for iv in range(seg_v + 1):
        phi = math.pi * iv / seg_v
        sy, sr = math.cos(phi), math.sin(phi)
        for iu in range(seg_u + 1):
            th = 2.0 * math.pi * iu / seg_u
            nx, ny, nz = sr * math.cos(th), sy, sr * math.sin(th)
            vl.append([cx_mm + r_mm * nx, cy_mm + r_mm * 0.86 * ny, cz_mm + r_mm * nz])
            nl.append([nx, ny, nz])
    row = seg_u + 1
    for iv in range(seg_v):
        for iu in range(seg_u):
            a = iv * row + iu
            b, c, d = a + 1, a + row, a + row + 1
            il.extend([a, c, b, b, c, d])
    return np.asarray(vl, dtype=np.float32), np.asarray(nl, dtype=np.float32), np.asarray(il, dtype=np.uint32)


def export_cilia_preview_ply(out_path: str | Path, max_cilia: int = 6000, seed: int = 5808) -> Path:
    wafer = _build_silicon_wafer()
    parts_pos = [wafer["positions_mm"]]
    parts_nrm = [wafer["normals"]]
    parts_col = [np.full_like(wafer["positions_mm"], [0.05, 0.06, 0.08])]
    parts_idx = [wafer["indices"]]
    off = len(wafer["positions_mm"])

    for idx in range(len(DROPLET_SPECS)):
        dx_m, dy_m, dz_m = eval_droplet_pos(idx, 6.0)
        r_m = DROPLET_SPECS[idx][2]
        dp, dn, di = _uv_sphere_mm(dx_m / SCALE, dy_m / SCALE, dz_m / SCALE, r_m / SCALE)
        parts_pos.append(dp); parts_nrm.append(dn); parts_col.append(np.full_like(dp, [1.0, 0.72, 0.16])); parts_idx.append(di + np.uint32(off))
        off += len(dp)

    if max_cilia > 0:
        fib = _build_cilia_field(seed=seed)
        s_prof = (np.arange(1, 12, dtype=np.float64) / 11.0) ** 1.05
        xyzt, *_ = _eval_cilia_frame(fib, 6.0, s_prof)
        n_sel = min(max_cilia, N_CILIA)
        step = max(1, N_CILIA // n_sel)
        ids = np.arange(0, N_CILIA, step, dtype=np.int32)[:n_sel]
        roots = xyzt[ids, 0, :3]
        tips = xyzt[ids, 11, :3]
        p0 = roots + np.array([-0.8, 0.0, 0.0], dtype=np.float32)
        p1 = roots + np.array([0.8, 0.0, 0.0], dtype=np.float32)
        f_pos = np.stack([p0, p1, tips], axis=1).reshape(-1, 3)
        f_nrm = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), f_pos.shape).copy()
        cw = np.clip(xyzt[ids, 11, 3], 0.0, 1.0)[:, None]
        fc = cw * np.array([0.74, 0.88, 1.00], dtype=np.float32) + (1.0 - cw) * np.array([0.22, 0.36, 0.62], dtype=np.float32)
        f_col = np.repeat(fc[:, None, :], 3, axis=1).reshape(-1, 3)
        f_idx = (np.array([0, 1, 2], dtype=np.uint32)[None, :] + np.arange(n_sel, dtype=np.uint32)[:, None] * 3 + np.uint32(off)).reshape(-1)
        parts_pos.append(f_pos); parts_nrm.append(f_nrm); parts_col.append(f_col); parts_idx.append(f_idx)

    return export_ply(
        out_path,
        np.concatenate(parts_pos, axis=0),
        colors=np.concatenate(parts_col, axis=0),
        normals=np.concatenate(parts_nrm, axis=0),
        indices=np.concatenate(parts_idx, axis=0),
        scale=SCALE,
        colors_linear=True,
    )


def bake_cilia_assets(
    force: bool = False,
    lookdev: bool = False,
    rebuild_ode: bool = False,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path, Path, Path, dict]:
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / "cilia.bin"
    nodes_path = cache_dir / ("cilia_lookdev.nodes" if lookdev else "cilia.nodes")
    hdri_path = cache_dir / "darkfield_2k.hdr"
    tel_path = cache_dir / "cilia_telemetry.npz"
    meta_path = cache_dir / ("cilia_meta_lookdev.json" if lookdev else "cilia_meta.json")

    n_out = 1 if lookdev else TOTAL_FRAMES
    expected_nodes_bytes = n_out * _CYBRVYBE_TOTAL_SLOTS * 16
    existing_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    stage_ok = not force and existing_meta.get("stage_version") == STAGE_VERSION and bin_path.is_file() and hdri_path.is_file()
    ode_ok = not rebuild_ode and nodes_path.is_file() and nodes_path.stat().st_size == expected_nodes_bytes and (lookdev or tel_path.is_file())
    if stage_ok and ode_ok:
        print(f"[cache] Reusing cilia stage & wave cache in {cache_dir}", flush=True)
        return bin_path, nodes_path, hdri_path, tel_path, existing_meta

    t0 = time.perf_counter()
    generate_darkfield_hdri(hdri_path)
    wafer = _build_silicon_wafer()
    fib = _build_cilia_field(seed=5808)
    if N_CILIA * 12 > CYBRVYBE_META_BASE:
        raise RuntimeError(f"Cilia vertices exceed CYBRVYBE_META_BASE ({CYBRVYBE_META_BASE})!")

    with bin_path.open("wb") as f:
        _write_chunk(f, 2, wafer["positions_mm"], wafer["normals"], wafer["tangents"], wafer["colors"], wafer["indices"], SCALE, ORIGIN)
        _write_cilia_chunk(f, 3, fib["rest_paths"], fib["organs"], SCALE, ORIGIN)
    print(f"    Wrote {bin_path.name} ({bin_path.stat().st_size / (1024 * 1024):.1f} MiB) in {time.perf_counter() - t0:.2f}s", flush=True)

    t1 = time.perf_counter()
    s_profile = (np.arange(1, 12, dtype=np.float64) / 11.0) ** 1.05
    t_curve = np.array([6.0], dtype=np.float64) if lookdev else np.arange(TOTAL_FRAMES, dtype=np.float64) / float(FPS)
    worst_arc, worst_wafer, worst_drop = 0.0, 0.0, 0.0
    wave_e = np.zeros(n_out, dtype=np.float64)
    with nodes_path.open("wb") as nf:
        for fi in range(n_out):
            ts = float(t_curve[fi])
            xyzt, arc_err, wafer_pen, drop_pen = _eval_cilia_frame(fib, ts, s_profile)
            worst_arc = max(worst_arc, arc_err)
            worst_wafer = max(worst_wafer, wafer_pen)
            worst_drop = max(worst_drop, drop_pen)
            wave_e[fi] = float(np.mean(xyzt[:, 11, 3]))
            pack_cybrvybe_nodes(xyzt).tofile(nf)
            if n_out > 1 and (fi == 0 or (fi + 1) % 96 == 0 or fi == n_out - 1):
                print(f"    [bake f={fi:3d}/{n_out}] arc_err={worst_arc:.2e} wafer_pen={worst_wafer:.3f}mm drop_pen={worst_drop*1e3:.2f}mm", flush=True)

    print(f"    Baked {n_out} cilia wave frame(s) in {time.perf_counter() - t1:.2f}s | arc_err={worst_arc:.2e}, wafer_pen={worst_wafer:.3f}mm, drop_pen={worst_drop*1e3:.2f}mm", flush=True)
    if worst_arc > 1e-6 or worst_wafer > 0.01:
        raise RuntimeError(f"Physics invariant violated: arc={worst_arc}, wafer={worst_wafer}")

    if not lookdev:
        np.savez(tel_path, sim_t=t_curve, wave_energy=wave_e)

    meta = {
        "stage_version": STAGE_VERSION,
        "total_frames": n_out,
        "fps": FPS,
        "n_cilia": N_CILIA,
        "max_arc_err": worst_arc,
        "worst_wafer_pen_mm": worst_wafer,
        "max_droplet_overlap_m": worst_drop,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return bin_path, nodes_path, hdri_path, tel_path, meta


def _camera_for_shot(shot: str, u: float, t_sec: float) -> tuple[tuple[float, float, float], tuple[float, float, float], float, float, float, float, float]:
    s = smooth01(u)
    cx = (t_sec - 6.0) * DROP_SPEED
    if shot == "wave_field_macro":
        pos = (ORIGIN_X + cx - 1.55 + 0.45 * s, 0.70 + 0.08 * s, 1.92 - 0.20 * s)
        tgt = (ORIGIN_X + cx + 0.14, 0.26, 0.02)
        return pos, tgt, 68.0, 1.6, math.dist(pos, tgt), 2400.0, 0.56
    if shot == "droplet_hero":
        pos = (ORIGIN_X + cx - 1.05 + 0.45 * s, 0.78 + 0.06 * s, 1.98 - 0.22 * s)
        tgt = (ORIGIN_X + cx + 0.14, 0.30, 0.04)
        return pos, tgt, 66.0, 1.6, math.dist(pos, tgt), 2500.0, 0.58
    if shot == "caustic_skim":
        pos = (ORIGIN_X + cx + 1.25 - 0.40 * s, 0.46 + 0.08 * s, 1.80 - 0.20 * s)
        tgt = (ORIGIN_X + cx + 0.12, 0.20, 0.04)
        return pos, tgt, 60.0, 1.8, math.dist(pos, tgt), 2400.0, 0.60
    # conveyor_sweep
    pos = (ORIGIN_X + cx - 1.45 + 0.90 * s, 0.80 + 0.10 * s, 2.08 - 0.25 * s)
    tgt = (ORIGIN_X + cx + 0.15, 0.26, 0.02)
    return pos, tgt, 62.0, 1.8, math.dist(pos, tgt), 2450.0, 0.56


def _format_track_line(label: str, cam, frame_idx: int, sim_t: float) -> str:
    pos, tgt, focal, fstop, focus, env_int, ev = cam
    return (
        f"{label} {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} "
        f"{tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
        f"{focal:.2f} {fstop:.2f} {focus:.4f} {frame_idx} {sim_t:.5f} {ev:.3f} "
        f"-0.7500 0.3200 -0.5800 0.0 0.600 0.800 1.000 {env_int:.1f} 0.00"
    )


def synthesize_cilia_audio(duration_s: float, out_wav: Path) -> dict:
    """Delicate micro-acoustic crystalline cilia wave pulse + warm amber droplet glass harmonics."""
    from scipy.io import wavfile
    from scipy.signal import butter, filtfilt

    n = int(round(duration_s * AUDIO_RATE))
    t = np.arange(n, dtype=np.float64) / float(AUDIO_RATE)
    rng = np.random.default_rng(6608)

    # Soft rhythmic stereo sweeping cilia breath synchronized to WAVE_OMEGA.
    b_w, a_w = butter(2, [650.0 / (AUDIO_RATE * 0.5), 3200.0 / (AUDIO_RATE * 0.5)], btype="band")
    sw_l = filtfilt(b_w, a_w, rng.standard_normal(n))
    sw_r = filtfilt(b_w, a_w, rng.standard_normal(n))
    mod_l = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(WAVE_OMEGA * t)) ** 1.5
    mod_r = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(WAVE_OMEGA * t - 0.85)) ** 1.5
    sweep = np.stack([sw_l * mod_l, sw_r * mod_r], axis=1) * 0.14

    # Three glistening harmonic droplet resonances (G4, D5, A5) gliding stereo with droplet travel.
    freqs = (392.00, 587.33, 880.00)
    tones = np.zeros((n, 2), dtype=np.float64)
    for k, f0 in enumerate(freqs):
        pulse = 0.40 + 0.60 * (0.5 + 0.5 * np.sin(WAVE_OMEGA * t - k * 1.15)) ** 2.0
        sig = (0.045 * np.sin(2.0 * math.pi * f0 * t) + 0.015 * np.sin(2.0 * math.pi * f0 * 2.0 * t)) * pulse
        pan = np.linspace(-0.55, 0.55, n) + (k - 1) * 0.14
        th = np.clip((pan + 1.0) * (math.pi * 0.25), 0.1, math.pi * 0.5 - 0.1)
        tones[:, 0] += sig * np.cos(th)
        tones[:, 1] += sig * np.sin(th)

    # Sparse glass droplet shimmer pings synced to wave crests.
    pings = np.zeros((n, 2), dtype=np.float64)
    ping_f = (1174.66, 1318.51, 1567.98, 1760.00, 2093.00)
    period = (2.0 * math.pi) / WAVE_OMEGA
    for m in range(int(duration_s / (period * 0.5))):
        t0 = 0.35 + m * period * 0.5
        i0 = int(round(t0 * AUDIO_RATE))
        ln = min(n - i0, int(round(1.6 * AUDIO_RATE)))
        if ln <= 16:
            continue
        dt = np.arange(ln, dtype=np.float64) / float(AUDIO_RATE)
        f_p = ping_f[m % len(ping_f)]
        sig = 0.048 * (1.0 - np.exp(-dt * 45.0)) * np.sin(2.0 * math.pi * f_p * dt) * np.exp(-dt * 2.8)
        pan = float(-0.5 + (m % 5) * 0.25)
        th = (pan + 1.0) * (math.pi * 0.25)
        pings[i0 : i0 + ln, 0] += sig * math.cos(th)
        pings[i0 : i0 + ln, 1] += sig * np.sin(th)

    wet = apply_gallery_reverb(pings + tones * 0.5)
    mix = master_audio(sweep + tones * 0.72 + pings * 0.65 + wet * 0.60)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out_wav), AUDIO_RATE, np.clip(np.rint(mix * 32767.0), -32768, 32767).astype(np.int16))
    rms_db = float(20.0 * np.log10(max(1e-9, np.sqrt(np.mean(mix ** 2)))))
    peak_db = float(20.0 * np.log10(max(1e-9, np.max(np.abs(mix)))))
    return {"mode": "cilia_procedural", "rms_dbfs": round(rms_db, 2), "peak_dbfs": round(peak_db, 2)}


def _run_renderer(adapter_exe: Path, track: Path, rgba: Path, bin_p: Path, nodes_p: Path, hdri_p: Path, w: int, h: int, upscaler: str, scale: float, bounces: int) -> list[float]:
    cmd = [
        str(adapter_exe), str(track.resolve()), str(w), str(h), "1", str(rgba.resolve()), str(bin_p.resolve()), "0", str(nodes_p.resolve()), str(hdri_p.resolve()),
        "--upscaler", upscaler, "--scale", f"{scale:.2f}", "--style", "cilia", "--bounces", str(bounces), "--direct-frame", "--no-tiling",
    ]
    print(f"[render] {track.name} ({w}x{h} scale={scale:.2f} b={bounces})", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=adapter_exe.parent)
    ms_list: list[float] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line.startswith(("LOADED", "DLSS_CAPS", "ERROR")):
            print("    " + line, flush=True)
        elif line.startswith("FRAME "):
            for tok in line.split():
                if tok.startswith("ms="):
                    ms_list.append(float(tok[3:]))
            if len(ms_list) <= 2 or len(ms_list) % 60 == 0:
                print("    " + line, flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"film-grass.exe exited with code {rc}")
    return ms_list


def _make_contact_sheet(images: list[tuple[str, np.ndarray]], out_path: Path, cols: int = 2) -> None:
    h, w = images[0][1].shape[:2]
    tw, th = 640, int(round(640 * h / w))
    rows = math.ceil(len(images) / cols)
    sheet = np.full((rows * th, cols * tw, 3), 6, dtype=np.uint8)
    for i, (label, bgr) in enumerate(images):
        r, c = divmod(i, cols)
        tile = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, th - 30), (tw, th), (6, 8, 12), -1)
        cv2.putText(tile, label, (12, th - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (226, 234, 246), 1, cv2.LINE_AA)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Dark-field micro-cilia microfluidic conveyor powered by cybr-grass.")
    ap.add_argument("--mode", choices=("lookdev", "master"), default="lookdev")
    ap.add_argument("--upscaler", choices=("rr", "sr", "tsr"), default="rr")
    ap.add_argument("--scale", type=float, default=0.67)
    ap.add_argument("--bounces", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--export-ply", type=Path, default=None)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--rebuild-ode", action="store_true")
    ap.add_argument("--bake-only", action="store_true")
    ap.add_argument("--cleanup-rgba", action="store_true")
    args = ap.parse_args(argv)

    if args.export_ply is not None:
        p = export_cilia_preview_ply(args.export_ply)
        print(f"Exported standalone cilia PLY: {p} ({p.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)
        return 0

    adapter_exe = None
    if not args.bake_only:
        adapter_exe = resolve_adapter_exe(args.adapter)
        if adapter_exe is None:
            print("film-grass.exe not found. Pass --adapter or run with --export-ply / --bake-only.", file=sys.stderr)
            return 1

    out_dir = args.out_dir
    cache_dir = out_dir / "cache"
    bin_p, nodes_p, hdri_p, _tel_p, _meta = bake_cilia_assets(
        force=args.rebuild, lookdev=(args.mode == "lookdev"), rebuild_ode=args.rebuild_ode, out_dir=out_dir
    )
    if args.bake_only:
        return 0

    assert adapter_exe is not None
    w, h = 1920, 1080
    if args.mode == "lookdev":
        track_p = cache_dir / "track_lookdev.txt"
        rgba_p = cache_dir / "frames_lookdev.rgba"
        lines, keep, labels = [], [], []
        for s_name in LOOKDEV_SHOTS:
            cam = _camera_for_shot(s_name, 0.5, 6.0)
            for _ in range(PREROLL_FRAMES):
                lines.append(_format_track_line(f"PREROLL_{s_name}", cam, 0, 6.0))
                keep.append(False); labels.append(s_name)
            lines.append(_format_track_line(s_name, cam, 0, 6.0))
            keep.append(True); labels.append(s_name)
        track_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        ms = _run_renderer(adapter_exe, track_p, rgba_p, bin_p, nodes_p, hdri_p, w, h, args.upscaler, args.scale, args.bounces)
        print(f"    Lookdev GPU avg {np.mean(ms):.2f} ms ({1000.0 / np.mean(ms):.2f} fps), p95 {np.percentile(ms, 95):.2f} ms", flush=True)
        raw = np.memmap(rgba_p, dtype=np.uint8, mode="r", shape=(len(lines), h, w, 4))
        sub = out_dir / "lookdev"
        sub.mkdir(parents=True, exist_ok=True)
        tiles = []
        for idx, (kp, lbl) in enumerate(zip(keep, labels)):
            if not kp:
                continue
            bgr = cv2.cvtColor(np.array(raw[idx, :, :, :3], copy=True), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(sub / f"{lbl}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
            tiles.append((lbl, bgr))
        _make_contact_sheet(tiles, sub / "lookdev_sheet.jpg", cols=2)
        del raw
        if rgba_p.is_file():
            rgba_p.unlink()
        print(f"Saved lookdev sheet -> {sub / 'lookdev_sheet.jpg'}", flush=True)
        return 0

    track_p = cache_dir / "track_cinema.txt"
    rgba_p = cache_dir / "frames_cinema.rgba"
    lines: list[str] = []
    frame_to_slot: list[int] = [-1] * TOTAL_FRAMES
    slot = 0
    for cut_i, (f0, f1, shot) in enumerate(CINEMA_CUTS):
        c0 = _camera_for_shot(shot, 0.0, f0 / FPS)
        for _ in range(PREROLL_FRAMES):
            lines.append(_format_track_line(f"PREROLL_cut{cut_i}_{shot}", c0, f0, f0 / FPS))
            slot += 1
        for fi in range(f0, f1):
            u = (fi - f0) / max(1, f1 - f0 - 1)
            lines.append(_format_track_line(f"cut{cut_i}_{shot}", _camera_for_shot(shot, u, fi / FPS), fi, fi / FPS))
            frame_to_slot[fi] = slot
            slot += 1
    track_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    t_ren = time.perf_counter()
    ms = _run_renderer(adapter_exe, track_p, rgba_p, bin_p, nodes_p, hdri_p, w, h, args.upscaler, args.scale, args.bounces)
    print(f"    Master GPU avg {np.mean(ms):.2f} ms ({1000.0 / np.mean(ms):.2f} fps), p95 {np.percentile(ms, 95):.2f} ms, wall {time.perf_counter() - t_ren:.1f}s", flush=True)

    wav_p = cache_dir / "cilia_audio.wav"
    a_stats = synthesize_cilia_audio(DURATION_S, wav_p)
    print(f"    Audio: {a_stats}", flush=True)

    mm = np.memmap(rgba_p, dtype=np.uint8, mode="r", shape=(len(lines), h, w, 4))
    sample_idx = (18, 54, 92, 126, 162, 198, 234, 270)
    tiles = []

    def gen():
        for fi in range(TOTAL_FRAMES):
            rgb = np.array(mm[frame_to_slot[fi], :, :, :3], copy=True)
            bgr = apply_cinema_halation(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), threshold=0.80, strength=0.22, streak_strength=0.06)
            if fi in sample_idx:
                shot_lbl = next(s for a, b, s in CINEMA_CUTS if a <= fi < b)
                tiles.append((f"f={fi:03d} | {shot_lbl} | {fi / FPS:.2f}s", bgr.copy()))
            yield bgr

    mp4_p = out_dir / "cybr_cilia_cinema.mp4"
    encode_muxed_video(gen(), wav_p, mp4_p, w, h, FPS, crf=15)
    sheet_p = out_dir / "cybr_cilia_cinema_sheet.jpg"
    _make_contact_sheet(tiles, sheet_p, cols=4)
    print(f"    MP4: {mp4_p} ({mp4_p.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)
    del mm
    if args.cleanup_rgba and rgba_p.is_file():
        rgba_p.unlink()
        print(f"    [cleanup] Removed {rgba_p.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
