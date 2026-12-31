"""Tests for cybr-cilia powered by cybr-grass."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import cybr_grass
import cybr_cilia
from cybr_cilia import cli


def test_public_imports() -> None:
    assert Path(cybr_grass.__file__).is_file()
    assert cybr_cilia.__version__ == "0.1.0"
    assert cli.N_CILIA == 20000
    assert len(cli.DROPLET_SPECS) == 3


def test_cilia_wave_and_wafer_invariants() -> None:
    fib = cli._build_cilia_field(seed=5808)
    s_prof = (np.arange(1, 12, dtype=np.float64) / 11.0) ** 1.05
    xyzt, arc_err, wafer_pen, _drop_pen = cli._eval_cilia_frame(fib, 6.0, s_prof)
    assert xyzt.shape == (cli.N_CILIA, 12, 4)
    assert np.all(np.isfinite(xyzt))
    assert arc_err < 1.0e-10
    assert wafer_pen == 0.0


def test_all_shots_valid() -> None:
    for shot in cli.LOOKDEV_SHOTS:
        for u in (0.0, 0.5, 1.0):
            pos, tgt, focal, fstop, fdist, env_int, ev = cli._camera_for_shot(shot, u, u * 12.0)
            assert all(math.isfinite(x) for x in (*pos, *tgt, focal, fstop, fdist, env_int, ev))
            assert pos[1] >= 0.30 and math.dist(pos, tgt) > 0.4


def test_export_ply_with_droplets(tmp_path: Path) -> None:
    out_ply = tmp_path / "cilia.ply"
    written = cli.export_cilia_preview_ply(out_ply, max_cilia=600)
    assert written == out_ply and out_ply.stat().st_size > 20_000
    assert out_ply.read_bytes().startswith(b"ply\nformat binary_little_endian 1.0\n")
