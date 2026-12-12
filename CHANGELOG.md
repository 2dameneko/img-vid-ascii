# Changelog

## 0.2.0 — 2026-12

**Real-time**
- `asciiplay` — terminal player that converts plain videos/images/folders live
  (no pre-conversion, instant hotkey reconfiguration); GUI viewer `asciiwin`;
  desktop mirror `asciidesk` (composits windows via PrintWindow — no flicker,
  never captures itself, DPI-scaled and multi-monitor displays calibrated).
- `ascii2video` now pipes frames straight into ffmpeg (no temp video, no
  second encode pass) and auto-picks/benchmarks a hardware encoder once
  (NVENC/QSV/AMF/x264).

**Format & tools**
- `.ascii` v2: row-copy delta frames, keyframe + seek table, 216-color layer,
  half-block mode (2× vertical resolution), VFR timestamps; v1 files stay
  fully readable and writable.
- Presets `--preset terminal|share|archive`; 20 charsets; dithering now
  opt-in (`--dither bayer|fs`); recursive folder inputs; Unicode paths;
  any tool without arguments prints full help.
- Optional Rust core (`rust/ascii_core`, PyO3 + rayon): +60% recording and
  native Floyd-Steinberg; pure-Python fallback unchanged.

**Numbers** (8 s clip / 4 981-frame sample, test machine)

| metric | value |
|---|---|
| video → `.ascii` | 386 frames/s |
| `.ascii` → MP4 | 41 frames/s (64 with Rust) |
| full 4 981-frame reconstruction | 78 s |

## 0.1.x — 2026

- Initial toolkit: video/image → `.ascii` (v1) and back with original audio,
  color modes, block/shade charsets, player with hotkeys and playlist support.

Full per-commit history: `git log`.
