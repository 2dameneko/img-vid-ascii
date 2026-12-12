"""Convert images/videos to the compact .ascii format (see ascii_common)."""
import argparse
import multiprocessing as _mp
import os
import shutil
import subprocess
import sys
import time
from functools import lru_cache

import cv2
import numpy as np

import ascii_common
from charsets import CHAR_SETS, DEFAULT_CHAR_SET

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

try:
    import ascii_core
    HAVE_RUST = True
except ImportError:  # pragma: no cover
    ascii_core = None
    HAVE_RUST = False

FFMPEG_PATH = 'ffmpeg'
FFPLAY_PATH = 'ffplay'
FFPROBE_PATH = 'ffprobe'

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
VIDEO_EXTENSIONS = ('.mp4', '.mkv', '.avi', '.mov', '.webm', '.m4v', '.gif',
                    '.wmv', '.flv', '.mpg', '.mpeg', '.3gp')

HALF_BLOCK_CHAR = '▀'

# Preset: sensible bundles of flags. Explicit CLI flags override the preset.
PRESETS = {
    'terminal': dict(fmt=1, color=False, halfblocks=False, dither='off',
                     width=None, charset=None),
    'share':    dict(fmt=2, color=True, halfblocks=False, dither='off',
                     width=160, charset='standard7'),
    'archive':  dict(fmt=2, color=True, halfblocks=False, dither='off',
                     width=240, charset='standard7'),
}


def setup_ffmpeg():
    global FFMPEG_PATH, FFPLAY_PATH, FFPROBE_PATH
    FFMPEG_PATH, FFPLAY_PATH, FFPROBE_PATH = ascii_common.setup_ffmpeg()


def get_char_set(name):
    return CHAR_SETS.get(name, CHAR_SETS[DEFAULT_CHAR_SET])


@lru_cache(maxsize=32)
def _char_lut(chars):
    """Cached numpy array of the charset characters (index -> character)."""
    return np.array(list(chars))


def extract_audio(video_path, output_path):
    try:
        cmd = [
            FFMPEG_PATH, '-i', video_path,
            '-map', '0:a:0',
            '-y',
            '-vn',
            '-acodec', 'copy',
            output_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        return result.returncode == 0
    except Exception as e:
        print(f"Warning: Could not extract audio: {e}")
        return False


# ---------------------------------------------------------------- quantization

@lru_cache(maxsize=1)
def _bayer8():
    m = np.array([
        [0, 32, 8, 40, 2, 34, 10, 42],
        [48, 16, 56, 24, 50, 18, 58, 26],
        [12, 44, 4, 36, 14, 46, 6, 38],
        [60, 28, 52, 20, 62, 30, 54, 22],
        [3, 35, 11, 43, 1, 33, 9, 41],
        [51, 19, 59, 27, 49, 17, 57, 25],
        [15, 47, 7, 39, 13, 45, 5, 37],
        [63, 31, 55, 23, 61, 29, 53, 21],
    ], dtype=np.float32) / 64.0
    return m


def apply_dither(gray, levels, mode):
    """Pre-quantization dithering on a resized grayscale block image."""
    if mode == 'off' or levels < 2:
        return gray
    step = 255.0 / (levels - 1)
    if mode == 'bayer':
        h, w = gray.shape
        tile = _bayer8()
        reps = (h // 8 + 1, w // 8 + 1)
        m = np.tile(tile, reps)[:h, :w]
        return np.clip(gray.astype(np.float32) + (m - 0.5) * step, 0, 255)
    if mode == 'fs':
        if HAVE_RUST:
            # native error diffusion (single-threaded sequential by nature)
            return np.asarray(ascii_core.fs_dither(
                np.ascontiguousarray(gray, dtype=np.uint8), levels))
        g = gray.astype(np.float32).copy()
        out = g.copy()
        h, w = g.shape
        for y in range(h):
            row_err = 0.0
            for x in range(w):
                old = g[y, x]
                q = min(255.0, max(0.0, round(old / step) * step))
                out[y, x] = q
                err = old - q
                if x + 1 < w:
                    g[y, x + 1] += err * 7 / 16
                if y + 1 < h:
                    if x > 0:
                        g[y + 1, x - 1] += err * 3 / 16
                    g[y + 1, x] += err * 5 / 16
                    if x + 1 < w:
                        g[y + 1, x + 1] += err * 1 / 16
        return out
    raise ValueError(f'unknown dither mode: {mode}')


def frame_to_ascii(frame, width, height, char_set, color=False,
                   halfblocks=False, dither='off', smooth=True):
    """Render one BGR frame.

    smooth=False disables all image enhancement: no CLAHE, nearest-neighbour
    downscale (raw pixel sampling, maximum sharpness, no smoothing at all).

    Returns (ascii_text, color_bytes_or_None). Color payload: one byte per
    cell (color_height rows), 6x6x6 palette index (r*36+g*6+b); in half-block
    mode color_height == 2*height (top/bottom half-cell colors).
    """
    grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if smooth:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(grayscale)
        resized = cv2.resize(enhanced, (width, height), interpolation=cv2.INTER_CUBIC)
    else:
        resized = cv2.resize(grayscale, (width, height), interpolation=cv2.INTER_NEAREST)
    chars_array = _char_lut(char_set['chars'])
    if dither != 'off':
        resized = apply_dither(resized, len(chars_array), dither)
    scale_factor = 255.0 / (len(chars_array) - 1)
    indices = np.clip((resized / scale_factor + 1e-6).astype(np.uint8),
                      0, len(chars_array) - 1)
    if halfblocks:
        row = HALF_BLOCK_CHAR * width
        ascii_text = '\n'.join([row] * height)
    else:
        ascii_text = '\n'.join(''.join(r) for r in chars_array[indices].tolist())

    colors = None
    if color:
        color_height = 2 * height if halfblocks else height
        small = cv2.resize(frame, (width, color_height), interpolation=cv2.INTER_AREA)
        q = ((small.astype(np.uint16) * 5 + 127) // 255)  # each channel 0..5
        b, g, r = q[..., 0], q[..., 1], q[..., 2]
        palette_idx = (r * 36 + g * 6 + b).astype(np.uint8)
        colors = palette_idx.tobytes()
    return ascii_text, colors


def process_frame_direct(frame, width, height_ratio, char_set):
    """Legacy API: one BGR frame -> ASCII-art string (no color/dither)."""
    new_height = int(width * height_ratio)
    return frame_to_ascii(frame, width, new_height, char_set)[0]


def write_frames_batch(output_path, ascii_frames, width):
    """Append v1 frames (separator of '='*width lines) to a file on disk."""
    with open(output_path, "a", encoding='utf-8', newline='\n') as f:
        ascii_common.write_frames_batch(f, ascii_frames, width)


def get_default_output_filename(input_path, char_set_name, compressed=False):
    base_name = os.path.splitext(input_path)[0]
    return f"{base_name}_{char_set_name}.ascii"


def get_optimal_ascii_dimensions(video_width, video_height):
    term_size = ascii_common.get_console_size()
    if term_size is None:
        # no console attached at all (GUI-launched, CI): a sane modern default
        # beats the 80x24 guess the old shutil.get_terminal_size() made
        print("Warning: terminal not detected, using 120x40 "
              "(override with -w / --fit WxH)")
        term_width, term_height = 120, 40
    else:
        term_width, term_height = term_size
    try:
        max_width = term_width - 1
        max_height = term_height - 1
        if max_width <= 0 or max_height <= 0:
            return 100, 50
        video_aspect = video_width / video_height
        if video_width >= video_height:
            ascii_width = min(max_width, 400)
            ascii_height = int(ascii_width / video_aspect / 2)
            if ascii_height > max_height:
                ascii_height = max_height
                ascii_width = int(ascii_height * video_aspect * 2)
        else:
            ascii_height = min(max_height, 100)
            ascii_width = int(ascii_height * video_aspect * 2)
            if ascii_width > max_width:
                ascii_width = max_width
                ascii_height = int(ascii_width / video_aspect / 2)
        ascii_width = max(20, ascii_width)
        ascii_height = max(10, ascii_height)
        return ascii_width, ascii_height
    except Exception as e:
        print(f"Warning: Could not determine optimal terminal size: {e}")
        return 100, 50


# ---------------------------------------------------------------- v2 writer

class V2FrameWriter:
    """Accumulates v2 binary frame records (raw/delta + keyframes)."""

    def __init__(self, keyframe_interval=300):
        self.kfi = max(1, keyframe_interval)
        self.prev_text = None
        self.prev_colors = None
        self.offset = 0
        self.seek_table = []
        self.buffer = []

    def add(self, text, colors, frame_idx):
        if frame_idx % self.kfi == 0 or self.prev_text is None:
            mode = ascii_common.MODE_KEY
            payload = text.encode('utf-8')
            cpart = colors
        else:
            mode = ascii_common.MODE_DELTA
            payload = ascii_common.rowdelta_encode(text, self.prev_text)
            cpart = colors
            if colors is not None and self.prev_colors is not None:
                xc = ascii_common.xor_bytes(self.prev_colors, colors)
                cpart = xc if xc is not None else colors
        if frame_idx % self.kfi == 0:
            self.seek_table.append([frame_idx, self.offset])
        rec = ascii_common.encode_frame_record(payload, cpart, mode)
        self.offset += len(rec)
        self.buffer.append(rec)
        self.prev_text, self.prev_colors = text, colors

    def flush(self, handle):
        if self.buffer:
            handle.write(b''.join(self.buffer))
            self.buffer.clear()


# ---------------------------------------------------------------- main conversion

def video_to_ascii(video_path, output_path=None, ascii_width=None, batch_size=1000,
                   extract_audio_flag=True, compress_flag=True, char_set_name=DEFAULT_CHAR_SET,
                   preserve_vfr=False, demo_all=False, fmt=1, color=False,
                   halfblocks=False, dither='off', keyframe_interval=300,
                   ascii_height=None, live=False, smooth=True):
    start_time = time.time()
    if demo_all:
        char_sets_list = list(CHAR_SETS.keys()) * 2
        print("Demo mode: Cycling through all character sets 2 times")
    else:
        char_sets_list = [char_set_name]

    if halfblocks:
        color = True           # half-block mode is a color mode
    if color and fmt < 2:
        fmt = 2                # the color layer needs v2 frame records
    if live:
        compress_flag = False  # live tails a plain file
        fmt = 1                # live streams v1 text frames
    temp_dir = ascii_common.make_temp_dir()
    temp_frames_path = os.path.join(temp_dir, "frames.bin" if fmt >= 2 else "frames.txt")
    temp_audio_path = os.path.join(temp_dir, "audio.aac")

    final_output_path = output_path
    if final_output_path is None:
        final_output_path = get_default_output_filename(video_path, char_set_name)

    is_image = video_path.lower().endswith(IMAGE_EXTENSIONS)
    frame = None
    cap = None
    if is_image:
        frame = ascii_common.imread_unicode(video_path)
        if frame is None:
            print("Error: Cannot open image file.")
            ascii_common.remove_tree(temp_dir)
            return
        fps = 1.0
        total_frames = 1
        video_width, video_height = frame.shape[1], frame.shape[0]
    else:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Error: Cannot open video file.")
            ascii_common.remove_tree(temp_dir)
            return
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if total_frames == 0:
            print("Error: Video file appears to be empty.")
            cap.release()
            ascii_common.remove_tree(temp_dir)
            return

    is_variable_fps = False
    frame_timestamps = []
    if not is_image and preserve_vfr and total_frames > 0:
        print("Analyzing frame timestamps for VFR support...")
        timestamps_available = True
        for i in range(min(100, total_frames)):
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)
            if timestamp == 0 and i > 0:
                timestamps_available = False
                break
            cap.read()
        if timestamps_available:
            is_variable_fps = True
            print("Variable frame rate detected")
        cap.release()
        cap = cv2.VideoCapture(video_path)

    if is_image:
        test_frame = frame
    else:
        ret, test_frame = cap.read()
        if not ret:
            print("Error: Cannot read video file.")
            cap.release()
            ascii_common.remove_tree(temp_dir)
            return
        cap.release()
        cap = cv2.VideoCapture(video_path)

    if ascii_width is None:
        calc_width, calc_height = get_optimal_ascii_dimensions(video_width, video_height)
        ascii_width = calc_width
        if ascii_height is None:
            ascii_height = calc_height
        print(f"Auto-calculated ASCII dimensions: {ascii_width}x{ascii_height} "
              f"(video: {video_width}x{video_height})")
    else:
        aspect_ratio = test_frame.shape[1] / test_frame.shape[0]
        if ascii_height is None:
            ascii_height = int(ascii_width / aspect_ratio / 2)
        print(f"Using ASCII size: {ascii_width}x{ascii_height}")

    print(f"Output file: {final_output_path}")
    fps_display = f"{fps:.2f}" if not is_variable_fps else "Variable"
    print(f"Video FPS: {fps_display}, Total Frames: {total_frames}")
    if live:
        print("Live mode: streaming plain .ascii (no compression/audio)")

    height_ratio = test_frame.shape[0] / test_frame.shape[1] / 2  # legacy metric

    audio_extracted = False
    if extract_audio_flag and not is_image and not live:
        print("Extracting audio...")
        audio_extracted = extract_audio(video_path, temp_audio_path)
        print("Audio extracted successfully" if audio_extracted else "Failed to extract audio")

    def build_metadata(processed):
        meta = {
            'fps': fps,
            'width': ascii_width,
            'height': ascii_height,
            'total_frames': processed,
            'video_width': video_width,
            'video_height': video_height,
            'has_audio': audio_extracted,
            'char_set': char_set_name if not demo_all else 'demo_all',
            'variable_fps': is_variable_fps,
            'timestamps': frame_timestamps if is_variable_fps else [],
            'demo_all': demo_all,
        }
        if fmt >= 2:
            meta['format'] = fmt
            meta['has_color'] = color
            meta['halfblocks'] = halfblocks
            meta['dither'] = dither
            meta['color_height'] = 2 * ascii_height if halfblocks else ascii_height
            meta['keyframe_interval'] = max(1, keyframe_interval)
        return meta

    frame_count = 0
    v2 = V2FrameWriter(keyframe_interval) if fmt >= 2 else None
    ascii_frames_buffer = []
    live_handle = None

    if demo_all:
        frames_per_charset = max(1, total_frames // len(char_sets_list))
        print(f"Each charset will be shown for approximately {frames_per_charset} frames")
    current_charset_index = 0
    frames_with_current_charset = 0
    char_set = get_char_set(char_sets_list[0]) if demo_all else get_char_set(char_set_name)
    if demo_all:
        print(f"Starting with charset: {char_set['name']}")

    def emit(text, colors):
        nonlocal frame_count
        frame_count += 1
        if v2 is not None:
            v2.add(text, colors, frame_count - 1)
        else:
            ascii_frames_buffer.append(text)

    def flush_buffer():
        if v2 is not None:
            with open(temp_frames_path, 'ab') as f:
                v2.flush(f)
        elif ascii_frames_buffer:
            if live:
                ascii_common.write_frames_batch(live_handle, ascii_frames_buffer,
                                                ascii_width)
                live_handle.flush()
            else:
                write_frames_batch(temp_frames_path, ascii_frames_buffer, ascii_width)
            ascii_frames_buffer.clear()

    try:
        if live:
            live_handle = open(final_output_path, 'w', encoding='utf-8', newline='\n')
            live_handle.write(ascii_common.encode_header(build_metadata(-1)))
            live_handle.flush()

        pbar = None
        if tqdm is not None and not is_image and sys.stderr.isatty() and not demo_all:
            pbar = tqdm(total=total_frames, unit='frame', smoothing=0.1)

        def process(fr):
            return frame_to_ascii(fr, ascii_width, ascii_height, char_set,
                                  color=color, halfblocks=halfblocks, dither=dither,
                                  smooth=smooth)

        if is_image:
            text, colors = process(frame)
            emit(text, colors)
            flush_buffer()
        else:
            try:
                while True:
                    timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 if is_variable_fps else None
                    ret, fr = cap.read()
                    if not ret:
                        break
                    if demo_all:
                        if (frames_with_current_charset >= frames_per_charset
                                and current_charset_index < len(char_sets_list) - 1):
                            current_charset_index += 1
                            char_set = get_char_set(char_sets_list[current_charset_index])
                            frames_with_current_charset = 0
                            print(f"Switching to charset: {char_set['name']}")
                        frames_with_current_charset += 1
                    if is_variable_fps:
                        frame_timestamps.append(timestamp)
                    text, colors = process(fr)
                    emit(text, colors)
                    if pbar is not None and frame_count % 25 == 0:
                        pbar.n = frame_count
                        pbar.refresh()
                    if frame_count % batch_size == 0:
                        flush_buffer()
                        if pbar is None and frame_count % 100 == 0:
                            print(f"Processed {frame_count}/{total_frames} frames")
                if ascii_frames_buffer or (v2 is not None and v2.buffer):
                    flush_buffer()
            finally:
                cap.release()
                if pbar is not None:
                    pbar.n = frame_count
                    pbar.close()

        metadata = build_metadata(frame_count if not live else -1)

        if live:
            live_handle.close()
            final_body_path = final_output_path
        else:
            # assemble: JSON header + frames (streamed copy)
            temp_body_path = os.path.join(temp_dir, "video.ascii")
            with open(temp_body_path, "wb") as out:
                out.write(ascii_common.encode_header(metadata).encode('utf-8'))
            if fmt >= 2:
                metadata['seek_table'] = v2.seek_table
                # rewrite header now that the seek table is known
                with open(temp_body_path, "wb") as out:
                    out.write(ascii_common.encode_header(metadata).encode('utf-8'))
            with open(temp_body_path, "ab") as out, open(temp_frames_path, "rb") as fr:
                shutil.copyfileobj(fr, out, length=1024 * 1024)
            final_body_path = temp_body_path
    finally:
        pass

    if not live:
        print("Creating final output...")
        ok = ascii_common.write_container(final_body_path, final_output_path,
                                          temp_audio_path if audio_extracted else None,
                                          compress=compress_flag)
        ascii_common.remove_tree(temp_dir)
        if not ok:
            return

    total_time = time.time() - start_time
    file_size = os.path.getsize(final_output_path) / (1024 * 1024)
    print(f"ASCII video saved to {final_output_path}")
    print(f"\n=== Conversion Statistics ===")
    print(f"Total time: {total_time:.2f} seconds")
    print(f"Frames processed: {frame_count}")
    print(f"Output file size: {file_size:.2f} MB")
    if total_time > 0:
        print(f"Processing speed: {frame_count/total_time:.1f} frames/second")


def parse_fit(value):
    for sep in ('x', 'X', '*', ':'):
        if sep in value:
            a, b = value.split(sep, 1)
            return int(a), int(b)
    raise argparse.ArgumentTypeError('--fit expects WIDTHxHEIGHT (e.g. 120x40)')


def main():
    ascii_common.setup_console()
    setup_ffmpeg()
    parser = ascii_common.FullHelpArgumentParser(
        description='Convert images/video to ASCII art')
    parser.add_argument('input_file', nargs='+',
                        help='Input video/image file(s) or folder(s) (folders are '
                             'processed recursively); with --probe .ascii file(s)/folder(s)')
    parser.add_argument('-o', '--output',
                        help='Output ASCII file path (default: input_name_charset.ascii)')
    parser.add_argument('-w', '--width', type=int,
                        help='ASCII output width (default: auto from terminal size)')
    parser.add_argument('--fit', type=parse_fit, metavar='WxH',
                        help='Exact ASCII output size, overrides -w and auto height')
    parser.add_argument('-b', '--batch-size', type=int, default=1000,
                        help='Batch size for processing (default: 1000)')
    parser.add_argument('--no-audio', action='store_true', help='Disable audio extraction')
    parser.add_argument('--no-compress', action='store_true',
                        help='Write an uncompressed plain .ascii file (no audio)')
    parser.add_argument('--vfr', action='store_true',
                        help='Preserve variable frame rate (experimental)')
    parser.add_argument('-c', '--charset', choices=CHAR_SETS.keys(), default=None,
                        help=f'Character set to use (default: {DEFAULT_CHAR_SET})')
    parser.add_argument('--demo-all', action='store_true',
                        help='Cycle through all character sets 2 times during conversion')
    parser.add_argument('--preset', choices=PRESETS.keys(), default=None,
                        help='Preset bundle: terminal (v1 compat) | share | archive (v2+color)')
    parser.add_argument('--format', dest='fmt', type=int, choices=(1, 2), default=None,
                        help='Container frame format: 1=text (default), '
                             '2=binary delta-coded with seek table')
    parser.add_argument('--color', action='store_true',
                        help='Store per-cell 6x6x6 color layer (needs a color-aware player)')
    parser.add_argument('--halfblocks', action='store_true',
                        help='Half-block color mode: full 2x vertical color resolution (implies --color)')
    parser.add_argument('--dither', choices=('off', 'fs', 'bayer'), default=None,
                        help='Pre-quantization dithering (default off; bayer is '
                             'video-stable, fs is best for still images)')
    parser.add_argument('--keyframe-interval', type=int, default=300,
                        help='v2: full frames every N frames (default 300)')
    parser.add_argument('--live', action='store_true',
                        help='Stream a plain .ascii as conversion proceeds (pair with player --follow)')
    parser.add_argument('--no-smooth', action='store_true',
                        help='Disable CLAHE contrast + cubic smoothing: raw nearest-neighbour sampling')
    parser.add_argument('--probe', action='store_true',
                        help='Print metadata of the given .ascii file(s) and exit')
    args = parser.parse_args()

    if args.probe:
        inputs = ascii_common.expand_inputs(args.input_file, ('.ascii',))
        for f in inputs:
            print(ascii_common.probe(f))
            print()
        return

    inputs = ascii_common.expand_inputs(args.input_file,
                                        IMAGE_EXTENSIONS + VIDEO_EXTENSIONS)
    if not inputs:
        print("Error: nothing to convert (no matching files found)")
        sys.exit(1)

    # resolve preset + explicit overrides
    preset = dict(PRESETS['terminal'])
    if args.preset:
        preset.update(PRESETS[args.preset])
    for name in ('fmt', 'width', 'dither'):
        explicit = getattr(args, name)
        if explicit is not None:
            preset[name] = explicit
    if args.fit:
        preset['width'] = args.fit[0]
    if args.color:
        preset['color'] = True
    if args.halfblocks:
        preset['color'] = True
    # color lives in the frame records of format v2; asking for color (or
    # half-blocks) without an explicit format transparently upgrades v1 -> v2
    if preset['color'] and args.fmt is None:
        if preset['fmt'] < 2:
            print("Note: color requires format v2, switching --format 2 "
                  "(files stay playable by all current tools)")
        preset['fmt'] = 2
    elif preset['color'] and preset['fmt'] < 2:
        print("Warning: --format 1 cannot store colors; color layer will be "
              "dropped (drop --format 1 or use --preset share)")
    if args.charset is None:
        args.charset = preset['charset'] or DEFAULT_CHAR_SET
    if args.output is not None and len(inputs) > 1:
        print("Error: -o cannot be used with multiple input files")
        sys.exit(1)

    if len(inputs) > 1:
        print(f"Batch mode: {len(inputs)} file(s) to convert")
    for input_file in inputs:
        output = args.output
        if output is None and len(inputs) > 1:
            output = get_default_output_filename(input_file, args.charset)
        video_to_ascii(input_file, output, preset['width'], args.batch_size,
                       not args.no_audio, not args.no_compress, args.charset,
                       args.vfr, args.demo_all, fmt=preset['fmt'],
                       color=preset['color'], halfblocks=args.halfblocks,
                       dither=preset['dither'],
                       keyframe_interval=args.keyframe_interval,
                       ascii_height=args.fit[1] if args.fit else None,
                       live=args.live, smooth=not args.no_smooth)


if __name__ == "__main__":
    main()
