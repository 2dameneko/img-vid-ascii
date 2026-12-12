"""Shared utilities for img-vid-ascii: ffmpeg paths, .ascii container and format.

Two on-disk frame encodings are supported (auto-detected by readers):

v1 (text, original format; fully backward compatible):
  first line = JSON metadata, then frames of ``height`` text lines separated
  by a line of ``=`` repeated ``width`` times.

v2 (binary, ``format`` >= 2 in metadata):
  first line = JSON metadata, then a binary stream of frame records:
    1 byte   flags: bits 0-1 mode (0 raw, 1 row-copy delta vs previous
             frame's text + XOR of color payloads, 2 keyframe-raw),
             bit 2 = record carries a color payload
    4 bytes  LE length, then UTF-8 frame text (no surrounding newlines)
    optional 4 bytes LE length + color payload: one byte per cell, 6x6x6
             RGB palette index (idx = r*36 + g*6 + b), ``width *
             color_height`` bytes (color_height == height, or 2*height in
             half-block mode).
  Delta chains reset every ``keyframe_interval`` frames; ``seek_table``
  (frame index -> byte offset) in the header enables O(keyframe) seek.

Container: ZIP (deflate-9 body + stored audio) with entries ``video.ascii``
+ optional ``audio.aac``; or a plain uncompressed file with the same body
(``--no-compress`` / ``--live``).
"""
import argparse
import base64
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zipfile

FFMPEG_FALLBACK = 'ffmpeg'
FFPLAY_FALLBACK = 'ffplay'
FFPROBE_FALLBACK = 'ffprobe'

ASCII_ENTRY = 'video.ascii'
AUDIO_ENTRY = 'audio.aac'
AUDIO_FALLBACK_EXTS = ('mp3', 'wav', 'flac', 'm4a')

MODE_RAW = 0
MODE_DELTA = 1
MODE_KEY = 2
FLAG_HAS_COLOR = 4
DEFAULT_KEYFRAME_INTERVAL = 300


# ---------------------------------------------------------------- ffmpeg

# Everything stays inside the installation folder: ffmpeg binaries live in
# <install>/ffmpeg/, caches in <install>/.cache, scratch in <install>/.tmp
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_FFMPEG_DIR = os.path.join(ROOT_DIR, 'ffmpeg')


def _exe(name):
    return name + ('.exe' if os.name == 'nt' and not name.endswith('.exe') else '')


def _local_ffmpeg_dir():
    """<install>/ffmpeg if it holds the executables (bin/ subdir tolerated)."""
    for cand in (LOCAL_FFMPEG_DIR, os.path.join(LOCAL_FFMPEG_DIR, 'bin')):
        if os.path.isfile(os.path.join(cand, _exe(FFMPEG_FALLBACK))):
            return cand
    return None


def _local_tool(dir_, name):
    return os.path.join(dir_, _exe(name))


def resolve_ffmpeg_paths():
    """Return (ffmpeg, ffplay, ffprobe) paths, preferring the copy shipped
    inside the installation folder; then ffmpeg-downloader; then system."""
    local = _local_ffmpeg_dir()
    if local:
        return (_local_tool(local, FFMPEG_FALLBACK), _local_tool(local, FFPLAY_FALLBACK),
                _local_tool(local, FFPROBE_FALLBACK))
    try:
        import ffmpeg_downloader as ffdl
        ffmpeg_path, ffplay_path, ffprobe_path = (ffdl.ffmpeg_path,
                                                  ffdl.ffplay_path,
                                                  ffdl.ffprobe_path)
        # ffdl returns None when the package is installed but ffmpeg was
        # never downloaded — that is not a usable path
        if ffmpeg_path:
            return (ffmpeg_path, ffplay_path or FFPLAY_FALLBACK,
                    ffprobe_path or FFPROBE_FALLBACK)
    except ImportError:
        pass
    except Exception as e:
        print(f"Warning: Could not get ffmpeg paths from ffmpeg-downloader: {e}")
        print("Falling back to system ffmpeg.")
    return FFMPEG_FALLBACK, FFPLAY_FALLBACK, FFPROBE_FALLBACK


def setup_ffmpeg():
    """Resolve the ffmpeg trio once and print where they come from.
    Returns (ffmpeg, ffplay, ffprobe); callers keep the pieces they need."""
    paths = resolve_ffmpeg_paths()
    if paths[0] != FFMPEG_FALLBACK:
        print(f"Using ffmpeg from: {paths[0]}")
        print(f"Using ffplay from: {paths[1]}")
        print(f"Using ffprobe from: {paths[2]}")
    else:
        print("ffmpeg-downloader not found. Using system ffmpeg tools.")
        print("Install it with: pip install ffmpeg-downloader")
    return paths


def _win_console_size():
    """Real console window size via CONOUT$ (works even when stdout is piped)."""
    if os.name != 'nt':
        return None
    import ctypes
    from ctypes import wintypes

    class COORD(ctypes.Structure):
        _fields_ = [('X', wintypes.SHORT), ('Y', wintypes.SHORT)]

    class SMALL_RECT(ctypes.Structure):
        _fields_ = [('Left', wintypes.SHORT), ('Top', wintypes.SHORT),
                    ('Right', wintypes.SHORT), ('Bottom', wintypes.SHORT)]

    class BUFINFO(ctypes.Structure):
        _fields_ = [('dwSize', COORD), ('dwCursorPosition', COORD),
                    ('wAttributes', wintypes.WORD), ('srWindow', SMALL_RECT),
                    ('dwMaximumWindowSize', COORD)]
    try:
        k = ctypes.windll.kernel32
        h = k.CreateFileW('CONOUT$', 0xC0000000, 3, None, 3, 0, None)
        if h in (-1, 0):
            return None
        try:
            bi = BUFINFO()
            if not k.GetConsoleScreenBufferInfo(h, ctypes.byref(bi)):
                return None
            w = bi.srWindow.Right - bi.srWindow.Left + 1
            lines = bi.srWindow.Bottom - bi.srWindow.Top + 1
            return (w, lines) if w > 0 and lines > 0 else None
        finally:
            k.CloseHandle(h)
    except Exception:
        return None


def setup_console():
    """Never crash printing names with accents/CJK into legacy-codepage pipes
    (interactive consoles are already UTF-16-capable; this covers pipes)."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors='replace')
        except Exception:
            pass


def add_ascii_mode_args(parser, default_width=None, width_help=None):
    """Live-ASCII mode flags shared by the GUI tools (-w/-c/--color/
    --dither/--halfblocks); converter/player keep their own variants."""
    parser.add_argument('-w', '--width', type=int, default=default_width,
                        help=width_help or 'initial internal ASCII width (chars)')
    parser.add_argument('-c', '--charset', default='standard',
                        help='glyph charset name (see charsets.py)')
    parser.add_argument('--color', action='store_true',
                        help='color glyphs (216-color palette)')
    parser.add_argument('--dither', choices=('off', 'bayer', 'fs'),
                        default='off', help='dithering (default: off)')
    parser.add_argument('--halfblocks', action='store_true',
                        help='color half-blocks, doubles vertical resolution')


def get_console_size():
    """Best-effort (columns, lines) of the terminal running the tool:
    COLUMNS/LINES env -> real tty (stdin/stdout/stderr) -> Windows CONOUT$
    -> None when no console exists at all (piped through a GUI, service...).
    Unlike shutil.get_terminal_size(), never silently pretends 80x24: the
    caller decides what to do when the answer is None."""
    cols = os.environ.get('COLUMNS')
    lines = os.environ.get('LINES')
    if cols and lines:
        try:
            return int(cols), int(lines)
        except ValueError:
            pass
    for fd in (0, 1, 2):
        try:
            ts = os.get_terminal_size(fd)
            if ts.columns > 0 and ts.lines > 0:
                return ts.columns, ts.lines
        except (OSError, ValueError):
            continue
    return _win_console_size()


class FullHelpArgumentParser(argparse.ArgumentParser):
    """Argparse parser that prints the FULL help (not just one usage line)
    when the command line is empty or has bad flags."""

    def error(self, message):
        self.print_help()
        print(f"\nError: {message}", file=sys.stderr)
        sys.exit(2)


def imread_unicode(path, flags=None):
    """cv2.imread that works with non-ASCII paths on Windows (cv2 encodes
    paths with the ANSI codepage and fails on Cyrillic/CJK names)."""
    import cv2
    import numpy as np
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        if buf.size:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR if flags is None else flags)
            if img is not None:
                return img
    except (OSError, ValueError):
        pass
    return cv2.imread(path, cv2.IMREAD_COLOR if flags is None else flags)


def imwrite_unicode(path, img):
    """cv2.imwrite that works with non-ASCII paths on Windows."""
    import cv2
    ext = os.path.splitext(path)[1] or '.png'
    try:
        ok, buf = cv2.imencode(ext, img)
        if ok:
            buf.tofile(path)
            return True
    except (OSError, ValueError):
        pass
    return cv2.imwrite(path, img)


def expand_inputs(paths, exts, strict=False):
    """Expand CLI input paths: directories are walked recursively and every
    file with a matching extension (case-insensitive) is included, sorted by
    path; plain files pass through (with `strict=True` they must match the
    extension too — used by the player/recorder which only eat .ascii).
    Missing paths are reported and skipped."""
    exts = tuple(e.lower() for e in exts)
    out = []
    for p in paths:
        if os.path.isdir(p):
            found = []
            for root, dirs, files in os.walk(p):
                dirs.sort()
                found += [os.path.join(root, f) for f in sorted(files)
                          if f.lower().endswith(exts)]
            if not found:
                print(f"Warning: no {'/'.join(exts[:3])}... files found in "
                      f"directory '{p}'")
            out += found
        elif os.path.isfile(p):
            if not strict or p.lower().endswith(exts):
                out.append(p)
        else:
            print(f"Error: path '{p}' not found")
    return out


def make_temp_dir():
    """Scratch dir inside the installation folder (.tmp), system temp fallback.
    Stale leftovers from crashed runs (older than 6 h) are purged on the way."""
    scratch = os.path.join(ROOT_DIR, '.tmp')
    try:
        os.makedirs(scratch, exist_ok=True)
        cutoff = time.time() - 6 * 3600
        for name in os.listdir(scratch):
            if not name.startswith('iascii_'):
                continue
            path = os.path.join(scratch, name)
            try:
                if os.path.getmtime(path) < cutoff and os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
            except OSError:
                pass
        return tempfile.mkdtemp(prefix='iascii_', dir=scratch)
    except OSError:
        return tempfile.mkdtemp(prefix='iascii_')


def remove_tree(path):
    try:
        shutil.rmtree(path)
    except OSError:
        pass


# ---------------------------------------------------------------- palette (6x6x6)

def _build_palette():
    palette = []
    for r in range(6):
        for g in range(6):
            for b in range(6):
                palette.append((r * 51, g * 51, b * 51))
    return tuple(palette)


PALETTE = _build_palette()  # index (r*36+g*6+b) -> (r, g, b)


def palette_rgb_bgr():
    """Palette as an (216, 3) BGR uint8 array (for OpenCV code)."""
    import numpy as np
    arr = np.array(PALETTE, dtype=np.uint8)[:, ::-1].copy()
    return arr


# ---------------------------------------------------------------- container

def read_ascii_payload(path):
    """Read the ``video.ascii`` payload out of a .ascii file (ZIP or plain).

    Returns (bytes, is_zip): bytes are the raw body (text for v1 — CRLF
    normalized — or binary for v2), is_zip tells which container was used.
    """
    try:
        with zipfile.ZipFile(path, 'r') as zf:
            names = zf.namelist()
            entry = ASCII_ENTRY if ASCII_ENTRY in names else next(
                (n for n in names if n.endswith('.ascii')), ASCII_ENTRY)
            data = zf.read(entry)
            is_zip = True
    except zipfile.BadZipFile:
        with open(path, 'rb') as f:
            data = f.read()
        is_zip = False
    if not _looks_binary(data):
        data_text = data.decode('utf-8', errors='replace').replace('\r\n', '\n').replace('\r', '\n')
        return data_text, is_zip
    return data, is_zip


def _looks_binary(data):
    """v2 bodies have a JSON first line too, but binary frames after it."""
    if isinstance(data, str):
        return False
    head = data.split(b'\n', 1)
    if len(head) < 2 or len(head[1]) == 0:
        return False
    try:
        meta = json.loads(head[0].decode('utf-8'))
    except (ValueError, UnicodeDecodeError):
        return False
    return int(meta.get('format', 1)) >= 2


def find_audio_in_dir(temp_dir):
    audio_file = os.path.join(temp_dir, AUDIO_ENTRY)
    if os.path.exists(audio_file):
        return audio_file
    for ext in AUDIO_FALLBACK_EXTS:
        candidate = os.path.join(temp_dir, f"audio.{ext}")
        if os.path.exists(candidate):
            return candidate
    return None


def extract_container(path, temp_dir):
    """Extract a .ascii container into *temp_dir*.

    Returns (ascii_file_path, audio_file_path_or_None); plain inputs are
    used in place.
    """
    try:
        with zipfile.ZipFile(path, 'r') as zf:
            zf.extractall(temp_dir)
    except zipfile.BadZipFile:
        return path, None
    except (OSError, zipfile.LargeFileError) as e:
        print(f"Error extracting files: {e}")
        return None, None
    ascii_file = os.path.join(temp_dir, ASCII_ENTRY)
    if not os.path.exists(ascii_file):
        for name in os.listdir(temp_dir):
            if name.endswith('.ascii'):
                ascii_file = os.path.join(temp_dir, name)
                break
    return ascii_file, find_audio_in_dir(temp_dir)


def write_container(ascii_path, output_path, audio_path=None, compress=True):
    """Wrap a body file into the final container.

    compress=True -> ZIP (deflate-9 body; v2 seek offsets refer to the
    decompressed body, which readers load as a whole); False -> plain copy.
    Audio is stored uncompressed (already-compressed codec data).
    """
    if not compress:
        if os.path.abspath(ascii_path) != os.path.abspath(output_path):
            shutil.copyfile(ascii_path, output_path)
        if audio_path:
            print("Warning: audio is only supported in compressed containers, skipped.")
        return True
    try:
        with zipfile.ZipFile(output_path, 'w') as zf:
            zf.write(ascii_path, ASCII_ENTRY,
                     compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
            if audio_path:
                # audio is already compressed; storing is faster and smaller
                zf.write(audio_path, AUDIO_ENTRY, compress_type=zipfile.ZIP_STORED)
        return True
    except (OSError, zipfile.LargeFileError) as e:
        print(f"Error creating compressed output: {e}")
        return False


# ---------------------------------------------------------------- header

def parse_header(text):
    """Split body text into (metadata dict, frames text). Raises ValueError."""
    if isinstance(text, bytes):
        text = text.decode('utf-8', errors='replace')
    lines = text.split('\n', 1)
    if len(lines) < 2:
        raise ValueError('Invalid file format: missing frames section')
    try:
        metadata = json.loads(lines[0])
    except json.JSONDecodeError as e:
        raise ValueError(f'Invalid metadata in file: {e}')
    return metadata, lines[1]


def encode_header(metadata):
    return json.dumps(metadata) + '\n'


# ---------------------------------------------------------------- v1 text frames

def split_frames(body, width, height, expected_count=None):
    """Parse a v1 frames section into clean frame strings (robust to '='
    lines inside content). Returns exactly ``expected_count`` frames
    (pad/truncate); each frame has exactly ``height`` '\\n'-joined lines."""
    separator = '=' * width
    frames = []
    current = []
    for line in body.split('\n'):
        if line == separator and len(current) >= height:
            frames.append(current[:height])
            current = []
        else:
            current.append(line)
    if current and any(ln.strip() for ln in current):
        frames.append(current[:height])

    out = []
    blank = '\n'.join([''] * height)
    for f in frames:
        if len(f) < height:
            f = f + [''] * (height - len(f))
        out.append('\n'.join(f))
    if expected_count is not None and expected_count >= 0:
        if len(out) > expected_count:
            out = out[:expected_count]
        elif len(out) < expected_count:
            if out:
                print(f"Warning: Only {len(out)} frames found, padding to {expected_count}")
            out += [blank] * (expected_count - len(out))
    return out


def write_frames_batch(handle, ascii_frames, width):
    """Append v1-format frames (separator line of '='*width) to an open file."""
    separator = "\n" + "=" * width + "\n"
    batch_output = []
    for ascii_art in ascii_frames:
        batch_output.append(ascii_art)
        batch_output.append(separator)
    handle.write(''.join(batch_output))


# ---------------------------------------------------------------- v2 binary frames

def encode_frame_record(payload, colors=None, mode=MODE_RAW):
    """One v2 frame record -> bytes.

    `payload` is the frame's raw UTF-8 bytes (already XOR-deltaed by the
    caller when mode is delta — XOR output is not valid UTF-8, so payloads
    are treated as opaque bytes end to end).
    """
    flags = mode & 0x03
    out = bytearray()
    out.append(flags | (FLAG_HAS_COLOR if colors is not None else 0))
    out += struct.pack('<I', len(payload))
    out += payload
    if colors is not None:
        out += struct.pack('<I', len(colors))
        out += colors
    return bytes(out)


def decode_frame_record(buf, pos):
    """Decode one v2 record at *pos*; returns (pos, mode, payload_bytes, colors_or_None)."""
    flags = buf[pos]
    (tlen,) = struct.unpack_from('<I', buf, pos + 1)
    payload = bytes(buf[pos + 5:pos + 5 + tlen])
    pos += 5 + tlen
    colors = None
    if flags & FLAG_HAS_COLOR:
        (clen,) = struct.unpack_from('<I', buf, pos)
        colors = bytes(buf[pos + 4:pos + 4 + clen])
        pos += 4 + clen
    return pos, flags & 0x03, payload, colors


def split_header(data):
    """Split raw body bytes into (metadata, rest_bytes)."""
    head, sep, rest = data.partition(b'\n')
    try:
        metadata = json.loads(head.decode('utf-8'))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f'Invalid metadata in file: {e}')
    return metadata, rest


def xor_bytes(a, b):
    return bytes(x ^ y for x, y in zip(a, b)) if len(a) == len(b) else None


def rowdelta_encode(text, prev_text):
    """Delta a frame vs the previous one: rows identical to the previous
    frame's row at the same position collapse to a 1-byte marker.
    (Measured on real footage: strictly not worse than XOR and plays nicely
    with DEFLATE — XOR output has higher entropy than plain text.)"""
    rows = text.split('\n')
    prows = prev_text.split('\n') if prev_text is not None else []
    out = bytearray()
    for y, row in enumerate(rows):
        if y < len(prows) and prows[y] == row:
            out.append(1)
        else:
            rb = row.encode('utf-8')
            out.append(0)
            out += struct.pack('<H', len(rb))
            out += rb
    return bytes(out)


def rowdelta_decode(payload, prev_text):
    prows = prev_text.split('\n') if prev_text is not None else []
    rows = []
    pos, n = 0, len(payload)
    while pos < n:
        flag = payload[pos]
        pos += 1
        if flag == 1:
            idx = len(rows)
            rows.append(prows[idx] if idx < len(prows) else '')
        else:
            (l,) = struct.unpack_from('<H', payload, pos)
            pos += 2
            rows.append(payload[pos:pos + l].decode('utf-8'))
            pos += l
    return '\n'.join(rows)


# ---------------------------------------------------------------- frame source

class LiveModeMixin:
    """Charset/color/dither/half-block/smooth hotkey logic shared by the
    live sources (LiveVideoSource for media files, DesktopSource for screen
    grabs). Subclasses hold the state (width/height/char_set_name/_charsets
    /dither/smooth/has_color/halfblocks) and implement _changed()."""

    DITHER_MODES = ('off', 'bayer', 'fs')

    def _update_color_height(self):
        self.color_height = 2 * self.height if self.halfblocks else self.height

    def toggle_color(self):
        self.has_color = not self.has_color
        if not self.has_color:
            self.halfblocks = False   # plain glyphs without color layer
        self._changed()

    def toggle_halfblocks(self):
        self.halfblocks = not self.halfblocks
        if self.halfblocks:
            self.has_color = True      # half-block mode is a color mode
        self._changed()

    def cycle_charset(self):
        names = list(self._charsets.keys())
        try:
            i = names.index(self.char_set_name)
        except ValueError:
            i = -1
        self.char_set_name = names[(i + 1) % len(names)]
        self._char_set = self._charsets[self.char_set_name]
        self._changed()

    def cycle_dither(self):
        self.dither = self.DITHER_MODES[
            (self.DITHER_MODES.index(self.dither) + 1) % len(self.DITHER_MODES)]
        self._changed()

    def toggle_smooth(self):
        self.smooth = not self.smooth
        self._changed()

    def status_line(self):
        return (f"[{self.width}x{self.height} charset={self.char_set_name} "
                f"dither={self.dither}"
                + (" color" if self.has_color else "")
                + (" half" if self.halfblocks else "")
                + (" smooth" if self.smooth else " raw") + "]")


class AsciiSource:
    """Unified frame access for v1 and v2 bodies with lazy v2 decoding."""

    def __init__(self, metadata, body):
        """body: str for v1, bytes (binary section only) for v2."""
        self.metadata = metadata
        self.width = int(metadata.get('width', 100))
        self.height = int(metadata.get('height', 50))
        self.format = int(metadata.get('format', 1))
        self.has_color = bool(metadata.get('has_color', False))
        self.halfblocks = bool(metadata.get('halfblocks', False))
        self.color_height = int(metadata.get('color_height', self.height))
        self.keyframe_interval = int(metadata.get('keyframe_interval',
                                                  DEFAULT_KEYFRAME_INTERVAL))
        self._decode_all = False
        if self.format >= 2:
            self._init_v2(body)
        else:
            count = metadata.get('total_frames')
            count = None if (count is None or count < 0) else count
            self.frames = split_frames(body, self.width, self.height,
                                       expected_count=count)
            self.count = len(self.frames)
            self._offsets = None
            self._decoded_upto = self.count  # everything is "decoded"
            self._last_text = ''
            self._last_colors = None

    # ---- v2 bookkeeping

    def _init_v2(self, body):
        if isinstance(body, str):
            body = body.encode('latin-1')
        self._buf = body
        # scan record headers once -> offset table
        self._offsets = []
        pos, n = 0, len(body)
        while pos < n:
            self._offsets.append(pos)
            flags = body[pos]
            (tlen,) = struct.unpack_from('<I', body, pos + 1)
            pos += 5 + tlen
            if flags & FLAG_HAS_COLOR:
                (clen,) = struct.unpack_from('<I', body, pos)
                pos += 4 + clen
        self.count = len(self._offsets)
        expected = self.metadata.get('total_frames', -1)
        if expected and expected >= 0 and self.count < expected:
            print(f"Warning: Only {self.count} frames found, expected {expected}")
        self._decoded_upto = -1
        self._last_text = ''      # text of the last decoded frame
        self._last_colors = None

    def _decode_v2_upto(self, i):
        buf = self._buf
        # delta chains must be decoded forward from the last keyframe
        if i < self._decoded_upto:
            kf = (i // self.keyframe_interval) * self.keyframe_interval
            self._decoded_upto = kf - 1
            self._last_text, self._last_colors = '', None
        pos = self._offsets[0] if self._decoded_upto < 0 else \
            self._offsets[min(self._decoded_upto + 1, self.count - 1)]
        text, colors = self._last_text, self._last_colors
        while self._decoded_upto < i:
            pos, mode, payload, colors_c = decode_frame_record(buf, pos)
            if mode == MODE_DELTA:
                text = rowdelta_decode(payload, text)
                if colors_c is not None and colors is not None:
                    xc = xor_bytes(colors, colors_c)
                    colors = xc if xc is not None else colors_c
                else:
                    colors = colors_c
            else:
                text = payload.decode('utf-8', errors='replace')
                colors = colors_c
            self._decoded_upto += 1
        self._last_text, self._last_colors = text, colors
        return text, colors

    # ---- public API

    def frame(self, i):
        """Return (text, colors_bytes_or_None) for frame *i*."""
        if self.format >= 2:
            return self._decode_v2_upto(i)
        text = self.frames[i]
        return text, None

    def all_frames(self):
        """Materialize (texts, colors_list_or_None) for all frames."""
        if self.format < 2:
            return self.frames, None
        texts = []
        colors = [] if self.has_color else None
        for i in range(self.count):
            t, c = self._decode_v2_upto(i)
            texts.append(t)
            if colors is not None:
                colors.append(c)
        return texts, colors


# ---------------------------------------------------------------- loading

def _source_from_payload(payload):
    """payload: raw bytes (or str) of the video.ascii body -> AsciiSource."""
    if isinstance(payload, str):
        payload = payload.encode('utf-8')
    if _looks_binary(payload):
        metadata, rest = split_header(payload)
        return AsciiSource(metadata, rest)
    text = payload.decode('utf-8', errors='replace') \
                 .replace('\r\n', '\n').replace('\r', '\n')
    metadata, rest = parse_header(text)
    return AsciiSource(metadata, rest)


def load_ascii(path):
    """Open a .ascii file (either container/encoding). Returns AsciiSource."""
    with open(path, 'rb') as f:
        raw = f.read()
    if raw[:2] == b'PK':
        with zipfile.ZipFile(path, 'r') as zf:
            names = zf.namelist()
            entry = ASCII_ENTRY if ASCII_ENTRY in names else next(
                (n for n in names if n.endswith('.ascii')), ASCII_ENTRY)
            raw = zf.read(entry)
    return _source_from_payload(raw)


def load_ascii_from_file(ascii_file_path):
    """Same as load_ascii but for an already-extracted video.ascii path."""
    with open(ascii_file_path, 'rb') as f:
        raw = f.read()
    return _source_from_payload(raw)


def probe(path):
    """Human-readable metadata summary for a .ascii file."""
    with open(path, 'rb') as f:
        magic = f.read(4)
    container = 'ZIP' if magic[:2] == b'PK' else 'plain'
    size = os.path.getsize(path) / (1024 * 1024)
    try:
        with zipfile.ZipFile(path, 'r') as zf:
            entries = zf.namelist() if container == 'ZIP' else []
    except (zipfile.BadZipFile, OSError):
        entries = []
    src = load_ascii(path)
    m = src.metadata
    lines = [
        f"File: {path}",
        f"Size: {size:.2f} MB  (container: {container}{', audio track' if 'audio.aac' in entries else ''})",
        (f"Format: v{src.format} (binary frames, row-copy delta, keyframes every "
         f"{src.keyframe_interval})" if src.format >= 2 else f"Format: v{src.format} (text)"),
        f"Frames: {src.count}  FPS: {m.get('fps')}  "
        f"Duration: {src.count / float(m.get('fps') or 1):.1f}s",
        f"ASCII size: {m.get('width')}x{m.get('height')}"
        + (f"  color: {m.get('color_height')} rows" if m.get('has_color') else ''),
        f"Charset: {m.get('char_set')}"
        + ('  [half-block mode]' if src.halfblocks else ''),
        f"Source video: {m.get('video_width')}x{m.get('video_height')}",
    ]
    if m.get('variable_fps'):
        lines.append(f"Variable frame rate: {len(m.get('timestamps', []))} timestamps")
    if m.get('demo_all'):
        lines.append("Demo mode: cycles through all charsets")
    return '\n'.join(lines)
