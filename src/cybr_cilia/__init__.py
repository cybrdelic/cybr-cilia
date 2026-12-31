"""Dark-field micro-cilia microfluidic conveyor showcase powered by cybr-grass."""

from .cli import (
    CINEMA_CUTS,
    DROPLET_SPECS,
    DURATION_S,
    FPS,
    LOOKDEV_SHOTS,
    N_CILIA,
    TOTAL_FRAMES,
    bake_cilia_assets,
    eval_droplet_pos,
    export_cilia_preview_ply,
    main,
    resolve_adapter_exe,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CINEMA_CUTS",
    "DROPLET_SPECS",
    "DURATION_S",
    "FPS",
    "LOOKDEV_SHOTS",
    "N_CILIA",
    "TOTAL_FRAMES",
    "bake_cilia_assets",
    "eval_droplet_pos",
    "export_cilia_preview_ply",
    "main",
    "resolve_adapter_exe",
]
