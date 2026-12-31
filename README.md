# cybr-cilia

**Dark-field micro-cilia microfluidic conveyor showcase powered by [`cybr-grass`](https://github.com/cybrdelic/cybr-grass).**

`20,000` translucent dark-sapphire micro-cilia (`2,800,768` tris) carpeted across a mirror-dark etched silicon wafer, driven by non-reciprocal metachronal wave kinematics (upright power stroke + curled recovery stroke) cradling `3` moving refractive amber glass microfluidic droplets with live dispersion and warm golden caustic lights (`arc_err = 1.61e-14`, wafer pen `0.000 mm`, peak trough droplet tip overlap `38.49 mm`). Rendered at `1920×1080 24 fps` in CybrVybe RT + NVIDIA DLSS 4.5 Ray Reconstruction (`scale=0.67`, `4` bounces, `AgX`, `f/1.4–1.8` dark-field macro optics).

![Dark-field micro-cilia microfluidic conveyor cinema showcase](media/cilia_cinema.gif)

![Dark-field micro-cilia 8-panel contact sheet](media/cilia_cinema_sheet.jpg)

## Measured Results
- **Physics (`288` frames @ `24 fps`):** `21.50 s` CPU bake | max arc-length error `1.61e-14` | wafer pen `0.000 mm` | worst-case droplet inner-radius tip overlap `38.49 mm` (remaining limitation during peak wave recovery trough)
- **GPU Render (`1920×1080`, `DLSS_RR`, `scale=0.67`, `4` bounces):** avg **`71.61 ms` (`13.97 fps`)**, p95 **`199.42 ms`**, wall `69.3 s`
- **Audio (`cilia_audio.wav`):** procedural sweeping micro-acoustic cilia wave pulse + stereo glass droplet harmonics + hall reflections (`rms -17.5 dBFS`, `peak -2.36 dBFS`, `I: -13.5 LUFS`, `LRA 0.8 LU`, `Peak -2.5 dBFS`)
- **Output (`cybr_cilia_cinema.mp4`):** `22.6 MiB`, `h264 1920×1080 bt709 24/1`, `aac 48 kHz stereo`, `12.0 s`
- **Verification:** `python -m pytest -v` — `4 passed` (`2.71 s`)

## Install & Usage

```powershell
# Pulls cybr-grass directly from GitHub
python -m pip install "git+https://github.com/cybrdelic/cybr-cilia.git"

# Standalone binary .ply preview including wafer, cilia & 3 droplets (no cybrvybe-engine required)
cybr-cilia --export-ply out/cilia_preview.ply

# Full 1080p 24 fps RT + DLSS 4.5 RR render (requires film-grass.exe from cybr-grass)
cybr-cilia --mode lookdev --upscaler rr --scale 0.67 --bounces 4
cybr-cilia --mode master --upscaler rr --scale 0.67 --bounces 4 --cleanup-rgba
```

## License

MIT
