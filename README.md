# img-vid-ascii

**Two-way ASCII art toolkit for images and videos** — convert to a compact
`.ascii` format and back, and play anything live in your terminal,
with original audio preserved.

[![Bad Apple PV demo — reconstructed from .ascii, original audio](https://raw.githubusercontent.com/2dameneko/img-vid-ascii/main/samples/video/Bad_Apple_PV_demo.ascii_demo.thumb.jpg)](https://raw.githubusercontent.com/2dameneko/img-vid-ascii/main/samples/video/Bad_Apple_PV_demo.ascii_demo.mp4)

*The clip above is a full round trip: video → color `.ascii` with the original
audio track → MP4 with sound. No quality was "cheated" — the player and the
reconstructing encoder read the same file.*

**v0.2 in one line:** one `.ascii` file now carries everything — delta-compressed
frames, 216-color layer, seek table and original AAC audio — so it is enough
to *play anywhere* and to *rebuild the video bit by bit*; plus a real-time
terminal player that converts on the fly.

---

## What's new in 0.2

- **`.ascii` v2 format** — row-copy delta frames + keyframe/seek table (instant
  seeking), per-cell 216-color palette, optional half-block mode (2× vertical
  resolution), embedded audio. v1 files still play and still convert back.
- **Real-time terminal player** (`asciiplay`) — plays `.ascii` files *and*
  converts plain videos/images live (no temp files), playlists whole folders,
  full hotkey control, tempo survives pause/seek.
- **Presets** — `--preset terminal|share|archive` picks format/colors/dither/width.
- **Auto everything** — ffmpeg/ffplay/ffprobe are auto-detected (bundled folder
  first), hardware encoders (NVENC/QSV/AMF) are auto-picked and benchmarked once.
- **Dithering is opt-in now** (`--dither bayer|fs`) — the raw pipeline got good
  enough that dither is a style choice, not a default.

## Gallery

Everything below is produced by the tools in this repo, in one command each.

**Round trip, side by side** — original (left) vs `.ascii` reconstruction (right),
`img2ascii winter_lights.jpg -w 200 --color`:

| Original | ASCII (color) |
|---|---|
| ![original](https://raw.githubusercontent.com/2dameneko/img-vid-ascii/main/samples/images/winter_lights.jpg) | ![ascii](https://raw.githubusercontent.com/2dameneko/img-vid-ascii/main/samples/images/winter_lights_standard_color.ascii.jpg) |

**Classic monochrome** — the `standard` char set, no color layer
(`img2ascii birch.jpg -w 180` / `img2ascii star.jpg -w 180`):

| ![birch](https://raw.githubusercontent.com/2dameneko/img-vid-ascii/main/samples/images/birch_standard_mono.ascii.jpg) | ![star](https://raw.githubusercontent.com/2dameneko/img-vid-ascii/main/samples/images/star_standard_mono.ascii.jpg) |
|---|---|

**Color half-blocks** (`img2ascii star.jpg -w 180 --halfblocks`) — every cell
is two color sub-rows, doubling vertical resolution:

![star half-blocks](https://raw.githubusercontent.com/2dameneko/img-vid-ascii/main/samples/images/star_half.ascii.jpg)

20 charsets ship in the box — from `standard`/`complex` text to `blocks`,
`shades`, `runic`, `geo`, and mix variants.

## Video samples

| Source | `.ascii` | Round-trip demo |
|---|---|---|
| 8 s AMV clip, 640×480 (887 KB re-encode) | 385 KB, color, v2 | [▶ MP4 reconstructed from the `.ascii`](https://raw.githubusercontent.com/2dameneko/img-vid-ascii/main/samples/video/AMV_anime_demo.ascii_demo.mp4) |
| 7 s night drive, 640×360 (761 KB) | 222 KB, half-blocks | [▶ MP4 reconstructed from the `.ascii`](https://raw.githubusercontent.com/2dameneko/img-vid-ascii/main/samples/video/night_drive.ascii_demo.mp4) |
| Bad Apple PV demo, with audio | 8.4 MB, color, v2 | [▶ MP4 reconstructed from the `.ascii`](https://raw.githubusercontent.com/2dameneko/img-vid-ascii/main/samples/video/Bad_Apple_PV_demo.ascii_demo.mp4) |

[![night drive — half-block color](https://raw.githubusercontent.com/2dameneko/img-vid-ascii/main/samples/video/night_drive.ascii_demo.thumb.jpg)](https://raw.githubusercontent.com/2dameneko/img-vid-ascii/main/samples/video/night_drive.ascii_demo.mp4)

A 1080p / 4981-frame source video (~26 MB) becomes **5.9 MB** (v1 classic) or
**8.4 MB** (v2 with colors and audio). Compactness vs. typical distribution
codecs is roughly 3–10×; vs. raw/uncompressed frames it is orders of magnitude.
The point is not only size — the file is *text-first*, seekable, playable in a
terminal, and fully reversible.

## Installation

```bash
pip install .
```

That's it. `ffmpeg` is found automatically (a `ffmpeg\` folder next to the
package, then `ffmpeg-downloader`, then `PATH`). No other dependencies are
required for images and `.ascii` files; OpenCV and numpy pull in with pip.

## One file does everything

```bash
# video / image -> .ascii  (folders work too, recursively)
img2ascii clip.mp4                    # auto width from terminal size
img2ascii photo.jpg --preset share    # colors + delta frames, width 160
img2ascii vid\ -w 120 --color         # convert a whole folder

# .ascii -> video / image  (the reverse tool)
ascii2video clip.ascii                  # rebuilds MP4 (audio comes back too)

# play, don't convert
asciiplay clip.mp4                    # live terminal ASCII, no temp file
asciiplay my.ascii                    # play a converted file, with audio
```

A `.ascii` file is self-sufficient: frames, char set, FPS, colors, seek table
and audio all live inside (ZIP container with a binary v2 body). Delete the
original — the `.ascii` still plays in the terminal, renders back to MP4,
and opens in the browser viewer.

### Hotkeys (player)

`SPACE` pause · `J/K` or `←/→` seek · `C` color · `N` char set · `D` dither ·
`T` half-blocks · `S` smooth resampling · `+/-` internal ASCII width · `W` save
current frame as `.ascii` · `V` save as `.mp4` · `G/P/R` frame exports ·
`PgUp/PgDn` prev/next file · `F1` help · `Q` quit. Loops by default;
`--no-repeat` to stop after one pass.

## Speed

Benchmark on the test machine (8 s 1080p clip, width 160–240; higher is better):

| metric | plain Python | + optional Rust core (`ascii_core`) |
|---|---|---|
| video → `.ascii`, frames/s | **386** | 382 |
| frame → ASCII micro-batch, frames/s | 1 797 | — |
| `.ascii` → MP4, frames/s | 41 | **64** |
| full 4 981-frame reconstruction, wall time | 121 s | **78 s** |

Real-time playback: conversion runs at 220–340 frames/s on ordinary 640×480
input, i.e. faster than any video plays, so `asciiplay` streams plain
video files live with zero pre-conversion and instant hotkey reconfiguration
(change char set or color *while* it plays — the pending frame re-renders
immediately).

## The `.ascii` format (v2)

- **ZIP container** (`video.ascii` + optional `audio.aac`) — survives being
  emailed, renamed, dragged into a player.
- **v1** (2019-style) — plain text frames, still fully supported both ways.
- **v2** — binary body: keyframes + row-copy deltas (~3–8× smaller than v1 at
  the same quality), a seek table for O(log n) jumps, per-cell 6×6×6 color
  layer, optional half-block encoding, optional VFR timestamps.
- **20 charsets** — from `standard`/`complex` text to `blocks`, `shades`,
  `runic`, `geo`, and mix variants.
- **Colors** are stored as a 216-entry palette per cell (terminal-safe), and
  half-block mode encodes two colored rows per character cell.

## Experimental

Short list of things that work but are not polished yet:

- **`rust/ascii_core`** — optional PyO3/rayon accelerator (mapping + atlas
  renderer + Floyd-Steinberg): speeds recording up ~60%, zero-regression path
  back to numpy.
- **Browser viewer** — `tools/viewer.html`, drop any `.ascii` on it (colors +
  audio work, no server needed).
- **Docker image** and Windows `.bat` launchers in `Experimental\`.
- Experimental extras for Windows: a GUI viewer (`asciiwin`) and a desktop
  mirror (`asciidesk`) that renders the screen area under its window as live
  ASCII — they work, but are not polished yet.

## Documentation

- `CHANGELOG.md` — every release, with benchmark tables

## License

MIT — see `LICENSE`.
