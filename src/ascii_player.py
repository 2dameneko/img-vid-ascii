"""Play .ascii files in the terminal with optional audio (ffplay).

Features: v1/v2 formats, truecolor ANSI for color files (auto-degrades to
plain when unsupported), half-block mode, --start/--seek, --follow (live tail
of a growing file written by the converter's --live mode), line-diff redraw.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import select
try:
    import msvcrt
except ImportError:
    msvcrt = None

import ascii_common

FFPLAY_PATH = 'ffplay'

# ANSI escapes work on Windows 10+ consoles and everywhere else (tput is Unix-only)
HIDE_CURSOR = "\033[?25l"
SHOW_CURSOR = "\033[?25h"
CLEAR_SCREEN = "\033[2J\033[H"

_FG_CACHE = {}
_HALFCACHE = {}


def _fg_esc(idx):
    esc = _FG_CACHE.get(idx)
    if esc is None:
        r, g, b = ascii_common.PALETTE[idx]
        esc = f"\x1b[38;2;{r};{g};{b}m"
        _FG_CACHE[idx] = esc
    return esc


def _half_esc(top_idx, bottom_idx):
    """Foreground=top half color, background=bottom half color, half block."""
    esc = _HALFCACHE.get((top_idx, bottom_idx))
    if esc is None:
        tr, tg, tb = ascii_common.PALETTE[top_idx]
        br, bg, bb = ascii_common.PALETTE[bottom_idx]
        esc = (f"\x1b[38;2;{tr};{tg};{tb}m"
               f"\x1b[48;2;{br};{bg};{bb}m▀")
        _HALFCACHE[(top_idx, bottom_idx)] = esc
    return esc


def setup_ffmpeg():
    global FFPLAY_PATH
    _, FFPLAY_PATH, _ = ascii_common.setup_ffmpeg()


class LiveVideoSource(ascii_common.LiveModeMixin):
    """Plays a normal video file as ASCII in real time (decode+convert on
    the fly — the converter runs far faster than playback, so no temp file).
    Exposes the same interface the player expects from .ascii sources, and
    supports live reconfiguration (charset/dither/color/half-blocks/size)
    from player hotkeys: the pending frame is re-converted instantly."""

    format = 1

    def __init__(self, path, width=None, char_set_name='standard', color=False,
                 fps_override=None, dither='off', halfblocks=False, smooth=True):
        import cv2
        import ascii_converter
        from charsets import CHAR_SETS, DEFAULT_CHAR_SET
        self._cv2 = cv2
        self._charsets = CHAR_SETS
        self._default_cs = DEFAULT_CHAR_SET
        self._converter = ascii_converter
        self._path = path
        if path.lower().endswith(ascii_converter.IMAGE_EXTENSIONS):
            img = ascii_common.imread_unicode(path)
            if img is None:
                raise ValueError(f'cannot open image: {path}')
            self._single = img
            self.fps = 1.0
            vw, vh = img.shape[1], img.shape[0]
            self.count = 1
        else:
            self._single = None
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise ValueError(f'cannot open video: {path}')
            self.fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
            self.count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps_override:
            self.fps = float(fps_override)
        self._aspect = (vw / vh) if vh else 1.0
        if width:
            w = int(width)
            h = max(2, int(w / self._aspect / 2))
        else:
            w, h = ascii_converter.get_optimal_ascii_dimensions(vw, vh)
        self.char_set_name = char_set_name if char_set_name in CHAR_SETS else DEFAULT_CHAR_SET
        self._char_set = CHAR_SETS[self.char_set_name]
        self.dither = dither if dither in self.DITHER_MODES else 'off'
        self.smooth = bool(smooth)
        self.has_color = bool(color)
        self.halfblocks = bool(halfblocks)
        if self.halfblocks:
            self.has_color = True      # half-block mode is a color mode
        self.width, self.height = w, h
        self._update_color_height()
        self._convert = ascii_converter.frame_to_ascii
        self._cap = None if self._single is not None else cv2.VideoCapture(path)
        self._next = 0
        self._last_raw = None
        self._last = (' ' * w + '\n' * (h - 1), None)
        if self._single is not None:
            self._last_raw = self._single
            self._reconvert()
            self._next = 1
        self.metadata = {
            'fps': self.fps, 'width': w, 'height': h,
            'total_frames': self.count, 'char_set': self.char_set_name,
            'variable_fps': False, 'timestamps': [], 'has_audio': True,
            'format': 1,
        }

    # -------------------------------------------------- live reconfig

    def _reconvert(self):
        """Re-render the pending frame with the current settings (instant
        feedback when a hotkey changes charset/dither/color/size)."""
        if self._last_raw is not None:
            self._last = self._convert(self._last_raw, self.width, self.height,
                                       self._char_set, color=self.has_color,
                                       halfblocks=self.halfblocks,
                                       dither=self.dither, smooth=self.smooth)

    def _changed(self):
        self._update_color_height()
        self.metadata['width'] = self.width
        self.metadata['height'] = self.height
        self.metadata['char_set'] = self.char_set_name
        self._reconvert()

    def resize(self, delta):
        """Width +/- delta characters, aspect preserved, clamped to the
        terminal (leaving one row for the status line)."""
        term = ascii_common.get_console_size()
        max_w = term[0] if term else self.width + 400
        max_h = (term[1] - 1) if term else 400
        w = max(20, min(int(self.width + delta), max_w))
        h = max(2, int(w / self._aspect / 2))
        while h > max_h and w > 20:
            w -= 2
            h = max(2, int(w / self._aspect / 2))
        if (w, h) != (self.width, self.height):
            self.width, self.height = w, h
            self._changed()

    # -------------------------------------------------- frames

    def frame(self, i):
        if self._single is not None:
            return self._last
        if self._cap is None or not self._cap.isOpened():
            return self._last
        if i == self._next - 1:      # redraw of the frame just delivered
            return self._last
        if i != self._next:  # seek (also handles repeat/backward)
            self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, max(0, i))
            self._next = i
        ret, fr = self._cap.read()
        if not ret:
            self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, max(0, i - self._next))
            return self._last
        self._next += 1
        self._last_raw = fr
        self._reconvert()
        return self._last

    def close(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None


class ASCIIVideoPlayer:
    def __init__(self, file_path, repeat=False, use_color=None, start_frame=0,
                 follow=False, source=None, audio_override=None):
        self.file_path = file_path
        self.repeat = repeat
        self.follow = follow
        self.paused = False
        self.audio_process = None
        self.temp_dir = None
        self.audio_file = audio_override
        self.fps = 30.0
        self.pause_start_time = None
        self.total_pause_time = 0
        self.audio_start_time = None
        self.char_set_name = 'standard'
        self.is_variable_fps = False
        self.frame_timestamps = []
        self.start_playback_time = None
        self.last_frame_time = 0
        self.is_single_frame = False
        self.start_frame = start_frame
        self.source = source
        self.live_source = source        # set only in live video/image mode
        self._last_shown_frame = 0
        self._prev_lines = None
        self.skip = 0                    # PgUp/PgDn: -1/1 playlist jump
        self.playlist_len = 1            # main() sets folder-playlist size
        self.quit_all = False            # Q/Esc inside a folder playlist
        self._help_on = False
        # color auto: on when the file has a color layer and stdout is a tty,
        # unless explicitly overridden
        self._use_color = use_color
        self._color_enabled = False

    # ------------------------------------------------------------ setup

    def extract_files(self):
        self.temp_dir = ascii_common.make_temp_dir()
        ascii_file, audio_file = ascii_common.extract_container(self.file_path, self.temp_dir)
        return ascii_file, audio_file

    def open_source(self, ascii_file):
        self.source = ascii_common.load_ascii_from_file(ascii_file)
        return self.adopt_source()

    def adopt_source(self):
        m = self.source.metadata
        self.fps = float(m.get('fps', 30.0))
        self.char_set_name = m.get('char_set', 'standard')
        self.is_variable_fps = m.get('variable_fps', False)
        self.frame_timestamps = m.get('timestamps', [])
        total = m.get('total_frames', 1)
        self.is_single_frame = (total == 1)
        if self.source.has_color and self._use_color is not False:
            self._color_enabled = True  # color files play in color unless --no-color
        return self.source

    def render_frame(self, i):
        """Frame *i* as a string ready for terminal output."""
        text, colors = self.source.frame(i)
        if not (self._color_enabled and colors is not None):
            return text
        lines = text.split('\n')
        w = self.source.width
        out = []
        if self.source.halfblocks:
            ch = self.source.color_height // self.source.height if self.source.height else 2
            for y, line in enumerate(lines):
                top = colors[y * ch * w:(y * ch + 1) * w] if ch >= 1 else None
                bottom = colors[(y * ch + 1) * w:(y * ch + 2) * w] if ch >= 2 else top
                if not top:
                    out.append('')
                    continue
                parts = []
                for x in range(min(w, len(top), len(bottom))):
                    parts.append(_half_esc(top[x], bottom[x]))
                out.append(''.join(parts) + "\x1b[0m")
        else:
            for y, line in enumerate(lines):
                row = colors[y * w:(y + 1) * w]
                if not row:
                    out.append(line)
                    continue
                chars = line[:w]
                out.append(''.join(_fg_esc(row[x]) + (chars[x] if x < len(chars) else ' ')
                                   for x in range(min(w, len(row)))) + "\x1b[0m")
        return '\n'.join(out)

    # ------------------------------------------------------------ drawing

    def draw_frame(self, frame_text):
        """Write only the lines that changed since the previous frame."""
        lines = frame_text.split('\n')
        if self._prev_lines is None:
            sys.stdout.write("\033[H" + frame_text)
        else:
            buf = []
            for y, line in enumerate(lines):
                if y >= len(self._prev_lines) or self._prev_lines[y] != line:
                    buf.append(f"\033[{y + 1}H{line}")
            if len(lines) < len(self._prev_lines):
                for y in range(len(lines), len(self._prev_lines)):
                    buf.append(f"\033[{y + 1}H" + ' ' * 200)
            sys.stdout.write(''.join(buf))
        self._prev_lines = lines
        sys.stdout.flush()

    # ------------------------------------------------------------ audio

    def play_audio(self, start_time=0):
        if not self.audio_file:
            return
        try:
            cmd = [FFPLAY_PATH, '-nodisp', '-autoexit', '-ss', str(start_time), self.audio_file]
            self.audio_process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                                  stderr=subprocess.DEVNULL)
            self.audio_start_time = time.time() - start_time
        except Exception as e:
            print(f"Warning: Could not play audio: {e}")

    def stop_audio_playback(self):
        if self.audio_process and self.audio_process.poll() is None:
            self.audio_process.terminate()
            try:
                self.audio_process.wait(timeout=1)
            except Exception:
                self.audio_process.kill()
        self.audio_process = None

    def get_audio_position(self):
        if self.audio_start_time is None:
            return 0
        return time.time() - self.audio_start_time

    def _anchor(self, frame_pos):
        """Rebase the playback clock so that *frame_pos* corresponds to 'now'.
        Without this, pauses/seeks leave start_playback_time pointing at the
        old position: frames then crawl (sleeping off the stale offset) and
        finally skip ahead when the expected-frame catch-up overtakes them."""
        self.start_playback_time = time.time() - self.total_pause_time - (
            frame_pos / self.fps if self.fps > 0 else 0)

    def toggle_pause(self):
        self.paused = not self.paused
        if self.paused:
            self.stop_audio_playback()
            self.pause_start_time = time.time()
            print("\n[PAUSED] SPACE resume, <-/-> seek, F1 help, Q/Esc stop")
        else:
            self.total_pause_time += time.time() - self.pause_start_time
            self.pause_start_time = None
            # resume exactly where the picture stands, no drift, and audio
            # from the same frame (a wall-clock audio position would include
            # the paused wall time)
            pos = self._last_shown_frame / self.fps if self.fps > 0 else 0
            self._anchor(self._last_shown_frame)
            self.play_audio(pos)
            print("\n[RESUMED]")

    def cleanup(self):
        self.stop_audio_playback()
        close = getattr(self.source, 'close', None)
        if close:
            try:
                close()
            except Exception:
                pass
        if self.temp_dir:
            ascii_common.remove_tree(self.temp_dir)

    # ------------------------------------------------------------ input

    LIVE_HELP = ("SPACE pause, J/K or <-/-> seek, C color, N charset, "
                 "D dither, T half-blocks, S smooth, +/- size, W .ascii, "
                 "V .mp4, G frame .ascii, P frame .png, R frame .txt, "
                 "F1/H help, PgUp/PgDn file, Q/Esc quit")
    ASCII_HELP = ("SPACE pause, J/K or <-/-> seek -+3s, G frame .ascii, "
                  "P frame .png, R frame .txt, V .mp4 render, F1 help, "
                  "PgUp/PgDn switch file, Q/Esc quit")
    # Windows extended keys: first code 224 (0xE0, nav cluster) or 0 (F-keys),
    # then the scan code. Codes: arrows H/P/K/M, Home/End G/O, PgUp/PgDn I/Q,
    # F1..F8 ';'<'='>'Y U I O, F11/F12 U V
    _EXT_KEYS = {
        '\xe0': {'H': 'up', 'P': 'down', 'K': 'seek_left', 'M': 'seek_right',
                 'G': 'home', 'O': 'end', 'I': 'pgup', 'Q': 'pgdn',
                 'S': 'f9', 'T': 'f10', 'U': 'f11', 'V': 'f12'},
        '\x00': {';': 'f1', '<': 'f2', '=': 'f3', '>': 'f4', 'Y': 'f5',
                 'U': 'f6', 'I': 'f7', 'O': 'f8'},
    }

    def _ext_key(self, first):
        try:
            return self._EXT_KEYS.get(first, {}).get(msvcrt.getwch())
        except Exception:
            return None

    def check_for_keypress(self):
        try:
            if select.select([sys.stdin], [], [], 0) == ([sys.stdin], [], []):
                char = sys.stdin.read(1)
                if char in ('k', 'K'):
                    return 'seek_right'
                if char in ('j', 'J'):
                    return 'seek_left'
                if char == '\x1b':
                    return self._read_escape()
                return char
        except Exception:
            pass
        if msvcrt and msvcrt.kbhit():
            try:
                char = msvcrt.getwch()
                if char in ('\x00', '\xe0'):       # arrows, PgUp/PgDn, F1...
                    return self._ext_key(char)
                if char in ('k', 'K'):
                    return 'seek_right'
                if char in ('j', 'J'):
                    return 'seek_left'
                return char
            except Exception:
                pass
        return None

    def _read_escape(self):
        """POSIX: bare Esc (quit) vs CSI/SS3 sequences: arrows, PgUp/PgDn, F1."""
        if select.select([sys.stdin], [], [], 0.02) != ([sys.stdin], [], []):
            return '\x1b'
        try:
            c2 = sys.stdin.read(1)
            if c2 == 'O':
                return {'P': 'f1', 'Q': 'f4'}.get(sys.stdin.read(1))
            if c2 != '[':
                return '\x1b'
            c3 = sys.stdin.read(1)
            simple = {'A': 'up', 'B': 'down', 'D': 'seek_left',
                      'C': 'seek_right', 'H': 'home', 'F': 'end'}
            if c3 in simple:
                return simple[c3]
            if c3 in ('5', '6'):
                sys.stdin.read(1)                   # '~'
                return 'pgup' if c3 == '5' else 'pgdn'
        except Exception:
            pass
        return None

    def _flush_input(self):
        """Drop stale keypresses (Windows arrows/type-ahead put extra codes
        in the buffer; without this the next file 'closes itself' instantly)."""
        if msvcrt:
            try:
                while msvcrt.kbhit():
                    msvcrt.getch()
            except Exception:
                pass
        else:
            try:
                import termios
                termios.tcflush(sys.stdin, termios.TCIOFLUSH)
            except Exception:
                pass

    # ------------------------------------------------------------ live hotkeys

    def _overlay(self, text):
        """Write *text* on the row right below the picture ('' clears it)."""
        h = self.source.height if self.source is not None else 0
        row = h + 1
        term = ascii_common.get_console_size()
        if term:
            row = min(row, term[1])
        sys.stdout.write(f"\033[{row}H{text}\x1b[K")
        sys.stdout.flush()

    def _toggle_help(self):
        self._help_on = not self._help_on
        if self._help_on:
            text = self.LIVE_HELP if self.live_source else self.ASCII_HELP
        elif self.live_source:
            text = self.live_source.status_line()
        else:
            text = ''
        self._overlay(text)

    def _live_key(self, key):
        """Handle a live-mode hotkey; True when the picture must be redrawn."""
        src = self.live_source
        k = key.lower()
        if k == 'c':
            src.toggle_color()
        elif k == 'n':
            src.cycle_charset()
        elif k == 'd':
            src.cycle_dither()
        elif k == 't':
            src.toggle_halfblocks()
        elif k == 's':
            src.toggle_smooth()
        elif key in ('+', '='):
            src.resize(+10)
        elif key in ('-', '_'):
            src.resize(-10)
        elif k == 'w':
            self._save_live()
        elif k == 'h':
            self._live_status(self.LIVE_HELP)
            return False            # help printed, picture unchanged
        else:
            return False
        self._color_enabled = src.has_color
        return True

    def _live_status(self, text=None):
        """Status/help line right under the picture."""
        self._overlay(text if text is not None
                      else self.live_source.status_line())

    def _save_live(self):
        """Write the source to .ascii using exactly the settings on screen."""
        import ascii_converter
        src = self.live_source
        out = ascii_converter.get_default_output_filename(src._path,
                                                          src.char_set_name)
        print(f"\nSaving {os.path.basename(out)} {src.status_line()} ...")
        sys.stdout.flush()
        resume_at = (self._last_shown_frame / self.fps) if self.fps > 0 else 0
        self.stop_audio_playback()
        try:
            ascii_converter.video_to_ascii(
                src._path, output_path=out, ascii_width=src.width,
                ascii_height=src.height, char_set_name=src.char_set_name,
                color=src.has_color, halfblocks=src.halfblocks,
                dither=src.dither, smooth=src.smooth,
                extract_audio_flag=src.count > 1,
                fmt=2 if src.has_color else 1)
            print(f"Saved: {out}")
        except Exception as e:
            print(f"Save failed: {e}")
            out = None
        # resume playback and audio from the same position (the save paused us)
        self._anchor(self._last_shown_frame)
        if self.audio_file and not self.paused:
            self.play_audio(resume_at)
        sys.stdout.write(CLEAR_SCREEN)
        self._prev_lines = None
        return out

    # ------------------------------------------------------- exporting

    def _export_base(self):
        src = self.live_source
        return os.path.splitext(src._path if src is not None
                                else self.file_path)[0]

    def _frame_metadata(self):
        """Metadata for the currently shown frame, from the live settings or
        from the playing .ascii itself."""
        src = self.live_source
        if src is not None:
            fmt = 2 if src.has_color else 1
            meta = {'fps': 1.0, 'width': src.width, 'height': src.height,
                    'total_frames': 1, 'has_audio': False,
                    'char_set': src.char_set_name,
                    'variable_fps': False, 'timestamps': []}
            if fmt >= 2:
                meta.update({'format': 2, 'has_color': True,
                             'halfblocks': src.halfblocks, 'dither': src.dither,
                             'color_height': src.color_height,
                             'keyframe_interval': 1})
        else:
            meta = dict(self.source.metadata)
            meta['total_frames'] = 1
            meta['fps'] = 1.0
            meta['has_audio'] = False
            meta['timestamps'] = []
            meta.pop('seek_table', None)
            fmt = meta.get('format', 1)
        return fmt, meta

    def _grab_frame(self, png=False):
        """G/P: the current frame as a standalone one-frame .ascii (G); with
        P it is additionally rendered to .png via the ascii2video renderer."""
        try:
            text, colors = self.source.frame(self._last_shown_frame)
        except Exception as e:
            print(f"Grab failed: {e}")
            return
        fmt, meta = self._frame_metadata()
        tmp = ascii_common.make_temp_dir()
        try:
            body = os.path.join(tmp, 'frame.ascii')
            with open(body, 'wb') as fh:
                if fmt >= 2:
                    meta['seek_table'] = [[0, 0]]
                fh.write(ascii_common.encode_header(meta).encode('utf-8'))
                if fmt >= 2:
                    fh.write(ascii_common.encode_frame_record(
                        text.encode('utf-8'), colors, ascii_common.MODE_KEY))
                else:
                    # write_frames_batch wants a text handle -> buffer first
                    import io
                    buf = io.StringIO()
                    ascii_common.write_frames_batch(buf, [text], meta['width'])
                    fh.write(buf.getvalue().encode('utf-8'))
            if png:
                out = self._export_base() + '_frame.png'
                import ascii_recorder
                print(f"Rendering {os.path.basename(out)} ...")
                sys.stdout.flush()
                ok = ascii_recorder.ASCIIVideoRecorder(body, out).record()
                print(('Saved: ' + out) if ok else 'PNG render failed')
            else:
                out = self._export_base() + '_frame.ascii'
                ok = ascii_common.write_container(body, out, compress=True)
                print(('Saved: ' + out) if ok else 'Save failed')
        except Exception as e:
            print(f"Grab failed: {e}")
        finally:
            ascii_common.remove_tree(tmp)
        # long operation: resync the clock and audio like any other save
        self._anchor(self._last_shown_frame)
        if self.audio_file and not self.paused:
            self.stop_audio_playback()
            self.play_audio(self._last_shown_frame / self.fps
                            if self.fps > 0 else 0)
        sys.stdout.write(CLEAR_SCREEN)
        self._prev_lines = None

    def _record_file(self, source, out_path):
        """Render a .ascii through the ascii2video pipeline (mp4/png)."""
        import ascii_recorder
        print(f"Rendering {os.path.basename(out_path)} ...")
        sys.stdout.flush()
        self.stop_audio_playback()
        try:
            ok = ascii_recorder.ASCIIVideoRecorder(source, out_path).record()
            print(('Saved: ' + out_path) if ok else 'Render failed')
        except Exception as e:
            print(f"Render failed: {e}")
        self._anchor(self._last_shown_frame)
        if self.audio_file and not self.paused:
            self.play_audio(self._last_shown_frame / self.fps
                            if self.fps > 0 else 0)
        sys.stdout.write(CLEAR_SCREEN)
        self._prev_lines = None

    def _grab_txt(self):
        """R: the current frame as a plain .txt (half-blocks expanded to two
        text rows), readable in any editor."""
        try:
            text, _ = self.source.frame(self._last_shown_frame)
        except Exception as e:
            print(f"Grab failed: {e}")
            return
        src = self.live_source
        halfblocks = src.halfblocks if src is not None \
            else getattr(self.source, 'halfblocks', False)
        if halfblocks:      # one ▀ row per two pixel rows -> expand
            lines = text.split('\n')
            text = '\n'.join(l + '\n' + l for l in lines)
        out = self._export_base() + '_frame.txt'
        try:
            with open(out, 'w', encoding='utf-8', newline='\r\n') as fh:
                fh.write(text)
            print(f"Saved: {out}")
        except OSError as e:
            print(f"Save failed: {e}")

    def _export_key(self, key):
        """G/P/V/R exports, available in live and .ascii playback alike:
        G current frame -> .ascii, P current frame -> .png,
        R current frame -> plain .txt,
        V whole thing -> .mp4 rendered in the current ASCII mode."""
        if key == 'g':
            self._grab_frame()
            return True
        if key == 'p':
            self._grab_frame(png=True)
            return True
        if key == 'r':
            self._grab_txt()
            return True
        if key == 'v':
            if self.live_source is not None:
                ascii_out = self._save_live()          # convert, current look
                if ascii_out:
                    self._record_file(ascii_out,
                                      os.path.splitext(ascii_out)[0] + '.mp4')
            else:
                self._record_file(self.file_path,
                                  self._export_base() + '_video.mp4')
            return True
        return False

    def _wait_key(self):
        """Blocking one-key read; decodes arrow/PgUp/PgDn/F1 sequences."""
        try:
            if msvcrt:
                c = msvcrt.getwch()
                if c in ('\x00', '\xe0'):
                    return self._ext_key(c)
                return c
            if select.select([sys.stdin], [], [], None) == ([sys.stdin], [], []):
                c = sys.stdin.read(1)
                if c == '\x1b':
                    return self._read_escape()
                return c
        except Exception:
            pass
        return None

    # ------------------------------------------------------------ timing

    def get_current_frame_vfr(self, elapsed_time):
        """Binary search: last frame whose timestamp is <= elapsed_time."""
        ts = self.frame_timestamps
        if not ts:
            return 0
        lo, hi, ans = 0, len(ts) - 1, 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if ts[mid] <= elapsed_time:
                ans = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return ans

    # ------------------------------------------------------------ playback

    def play(self):
        if self.source is not None:          # live video/image mode
            source = self.adopt_source()
            ascii_file = None
        else:
            ascii_file, self.audio_file = self.extract_files()
            if not ascii_file:
                print("Error: Could not extract video file")
                self.cleanup()
                return
            try:
                source = self.open_source(ascii_file)
            except (ValueError, OSError) as e:
                print(f"Error: {e}")
                self.cleanup()
                return

        frame_width, frame_height = source.width, source.height
        total_frames = source.count
        color_note = ' (color)' if self._color_enabled else ''
        fps_display = f"{self.fps:.2f}" if not self.is_variable_fps else "Variable"
        print(f"Total Frames: {total_frames}, FPS: {fps_display}, "
              f"Resolution: {frame_width}x{frame_height}{color_note}"
              + (' [half-blocks]' if source.halfblocks else f", Charset: {self.char_set_name}"))
        if self.audio_file:
            print("Audio track detected")
        if self.source.format >= 2:
            print(f"Format v{self.source.format}: delta-coded frames, "
                  f"keyframes every {source.keyframe_interval}, seekable")
        try:
            term_size = ascii_common.get_console_size()
            if term_size is not None:
                term_width, term_height = term_size
                if term_width < frame_width or term_height < frame_height:
                    print(f"Warning: Terminal size ({term_width}x{term_height}) is smaller than "
                          f"video resolution ({frame_width}x{frame_height})")
        except Exception:
            pass

        sys.stdout.write(HIDE_CURSOR)
        self._flush_input()   # keys left over from the previous file/step

        if total_frames <= 1 and not self.follow:
            try:
                note = (self.LIVE_HELP if self.live_source
                        else "any key next, PgUp/PgDn file, F1 help, Q/Esc quit")
                print(f"Starting playback... ({note})")
                sys.stdout.write(CLEAR_SCREEN + "\033[H")
                sys.stdout.flush()
                self._last_shown_frame = 0
                self.draw_frame(self.render_frame(0))
                sys.stdout.write('\n')
                if self.live_source:
                    # hotkeys keep working on a still image too
                    self._live_status()
                    while True:
                        key = self._wait_key()
                        if key in ('pgup', 'pgdn'):
                            if self.playlist_len > 1:
                                self.skip = -1 if key == 'pgup' else 1
                                break
                        if key == 'f1':
                            self._toggle_help()
                            continue
                        if key in ('g', 'p', 'v', 'r'):
                            self._export_key(key)
                            sys.stdout.write(CLEAR_SCREEN + "\033[H")
                            self._prev_lines = None
                            self.draw_frame(self.render_frame(0))
                            sys.stdout.write('\n')
                            self._live_status()
                            continue
                        if (key is None or key.lower() == 'q'
                                or ord(key) in (3, 27)):   # Ctrl+C / Esc
                            self.quit_all = True
                            break
                        if not self._live_key(key):
                            break               # any other key: next file
                        sys.stdout.write(CLEAR_SCREEN + "\033[H")
                        self._prev_lines = None
                        self.draw_frame(self.render_frame(0))
                        sys.stdout.write('\n')
                        self._live_status()
                else:
                    self._flush_input()
                    while True:
                        key = self._wait_key()
                        if key in ('pgup', 'pgdn'):
                            if self.playlist_len > 1:
                                self.skip = -1 if key == 'pgup' else 1
                                break
                        if key == 'f1':
                            self._toggle_help()
                            continue
                        if key in ('g', 'p', 'v', 'r'):
                            self._export_key(key)
                            sys.stdout.write(CLEAR_SCREEN + "\033[H")
                            self._prev_lines = None
                            self.draw_frame(self.render_frame(0))
                            sys.stdout.write('\n')
                            continue
                        if (key is None or key.lower() == 'q'
                                or ord(key) in (3, 27)):   # Ctrl+C / Esc
                            self.quit_all = True
                        break                   # any key closes this file
            except KeyboardInterrupt:
                print("\nPlayback stopped.")
                self.quit_all = True
            except Exception as e:
                print(f"\nError during playback: {e}")
            finally:
                self.cleanup()
                sys.stdout.write(SHOW_CURSOR + CLEAR_SCREEN)
                sys.stdout.flush()
            return

        start_frame = min(self.start_frame, max(0, total_frames - 1))
        start_time_offset = 0.0
        if self.is_variable_fps and self.frame_timestamps:
            start_time_offset = self.frame_timestamps[start_frame]
        elif self.fps > 0:
            start_time_offset = start_frame / self.fps
        if self.audio_file:
            self.play_audio(start_time_offset)
        try:
            keys_help = (self.LIVE_HELP if self.live_source
                         else self.ASCII_HELP)
            print(f"Starting playback... {keys_help}")
            sys.stdout.write(CLEAR_SCREEN)
            sys.stdout.flush()
            frame_index = start_frame
            self.start_playback_time = time.time() - start_time_offset
            self.total_pause_time = 0
            while True:
                if frame_index >= source.count:
                    if self.follow and ascii_file:
                        # reload the growing file
                        try:
                            fresh = ascii_common.load_ascii_from_file(ascii_file)
                            self.source = fresh
                            finalized = fresh.metadata.get('total_frames', -1) >= 0
                            if fresh.count <= source.count and finalized:
                                break
                        except Exception:
                            pass
                        time.sleep(0.15)
                        continue
                    if self.repeat:
                        frame_index = 0
                        self.total_pause_time = 0
                        self._anchor(0)
                        self._prev_lines = None
                        if self.audio_file and not self.paused:
                            self.stop_audio_playback()
                            self.play_audio()
                    else:
                        break
                if self.paused:
                    key = self.check_for_keypress()
                    if key == ' ':
                        self.toggle_pause()
                    elif key in ('pgup', 'pgdn'):
                        if self.playlist_len > 1:
                            self.skip = -1 if key == 'pgup' else 1
                            break
                    elif key == 'f1':
                        self._toggle_help()
                    elif key in ('seek_left', 'seek_right') and not self.is_single_frame:
                        step = int(self.fps * 3)
                        frame_index = max(0, min(
                            frame_index + (step if key == 'seek_right' else -step),
                            source.count - 1))
                        self._anchor(frame_index)
                        self._prev_lines = None
                        self._last_shown_frame = frame_index
                        self.draw_frame(self.render_frame(frame_index))
                    elif key in ('g', 'p', 'v', 'r'):
                        self._export_key(key)
                        self._prev_lines = None
                        self._last_shown_frame = max(0, frame_index - 1)
                        self.draw_frame(self.render_frame(self._last_shown_frame))
                        if self.live_source:
                            self._live_status()
                    elif key is not None and (ord(key) == 3
                                              or key.lower() == 'q'
                                              or ord(key) == 27):
                        raise KeyboardInterrupt()   # Q/Esc stop while paused
                    elif key is not None and self.live_source \
                            and self._live_key(key):
                        self._prev_lines = None
                        self._last_shown_frame = max(0, frame_index - 1)
                        self.draw_frame(self.render_frame(self._last_shown_frame))
                        self._live_status()
                    time.sleep(0.1)
                    continue
                key = self.check_for_keypress()
                if key == ' ':
                    self.toggle_pause()
                    continue
                elif key == 'seek_right':
                    frame_index = min(frame_index + int(self.fps * 3), source.count - 1)
                    self._anchor(frame_index)
                    if self.audio_file:
                        self.stop_audio_playback()
                        self.play_audio(frame_index / self.fps if self.fps > 0 else 0)
                    self._prev_lines = None
                    self._last_shown_frame = frame_index
                    continue
                elif key == 'seek_left':
                    frame_index = max(frame_index - int(self.fps * 3), 0)
                    self._anchor(frame_index)
                    if self.audio_file:
                        self.stop_audio_playback()
                        self.play_audio(frame_index / self.fps if self.fps > 0 else 0)
                    self._prev_lines = None
                    self._last_shown_frame = frame_index
                    continue
                elif key == 'f1':
                    self._toggle_help()
                    continue
                elif key in ('pgup', 'pgdn'):
                    if self.playlist_len > 1:
                        self.skip = -1 if key == 'pgup' else 1
                        break
                    continue
                elif key in ('g', 'p', 'v', 'r'):
                    self._export_key(key)
                    self._prev_lines = None
                    self._last_shown_frame = max(0, frame_index - 1)
                    self.draw_frame(self.render_frame(self._last_shown_frame))
                    if self.live_source:
                        self._live_status()
                    continue
                elif key is not None and self.live_source and self._live_key(key):
                    self._prev_lines = None
                    self._last_shown_frame = max(0, frame_index - 1)
                    self.draw_frame(self.render_frame(self._last_shown_frame))
                    self._live_status()
                    continue
                elif key is not None and (ord(key) == 3 or key.lower() == 'q'
                                          or ord(key) == 27):   # Ctrl+C/Q/Esc
                    raise KeyboardInterrupt()
                elapsed_time = (time.time() - self.start_playback_time) - self.total_pause_time
                if self.is_variable_fps and self.frame_timestamps:
                    target = self.get_current_frame_vfr(elapsed_time)
                    frame_index = max(frame_index, target)
                else:
                    expected_frame = int(elapsed_time * self.fps)
                    if expected_frame > frame_index:
                        frame_index = expected_frame
                if frame_index >= source.count:
                    continue  # follow loop will reload
                self._last_shown_frame = frame_index
                self.draw_frame(self.render_frame(frame_index))
                if self.is_variable_fps and self.frame_timestamps \
                        and frame_index + 1 < len(self.frame_timestamps):
                    frame_duration = (self.frame_timestamps[frame_index + 1]
                                      - self.frame_timestamps[frame_index])
                    sleep_time = max(0, frame_duration - 0.001)
                elif self.is_variable_fps:
                    sleep_time = 1.0 / self.fps if self.fps > 0 else 0.033
                else:
                    next_frame_time = (self.start_playback_time + (frame_index + 1) / self.fps
                                       + self.total_pause_time)
                    sleep_time = next_frame_time - time.time()
                if sleep_time > 0:
                    time.sleep(min(sleep_time, 0.1))
                frame_index += 1
        except KeyboardInterrupt:
            print("\nPlayback stopped.")
            self.quit_all = True
        except Exception as e:
            print(f"\nError during playback: {e}")
        finally:
            self.cleanup()
            sys.stdout.write(SHOW_CURSOR + CLEAR_SCREEN)
            sys.stdout.flush()


def parse_start(value):
    if 's' in value or '.' in value or ':' in value:
        v = value.rstrip('sS')
        if ':' in v:
            parts = [float(p) for p in v.split(':')]
            seconds = 0.0
            for p in parts:
                seconds = seconds * 60 + p
            return ('sec', seconds)
        return ('sec', float(v))
    return ('frame', int(value))


def main():
    ascii_common.setup_console()
    setup_ffmpeg()
    parser = ascii_common.FullHelpArgumentParser(
        description='Play ASCII images/video file')
    parser.add_argument('input_file', help='Path to the ASCII image/video file, '
                        'or a folder to play all .ascii files in it, in order; '
                        'a folder/file of normal images or videos is played '
                        'as live ASCII in real time')
    parser.add_argument('--repeat', action='store_true', default=None,
                        help='Repeat playback endlessly (default for single files)')
    parser.add_argument('--no-repeat', action='store_false', dest='repeat',
                        help='Play once and stop')
    parser.add_argument('--no-color', action='store_true',
                        help='Disable ANSI color even for color files')
    parser.add_argument('--color', action='store_true',
                        help='Force color output for plain files too (no-op without a color layer)')
    parser.add_argument('--start', type=parse_start, default=None,
                        help='Start at frame N, seconds (e.g. 30 or 30s) or mm:ss')
    parser.add_argument('--follow', action='store_true',
                        help='Live-tail a growing .ascii written by converter --live')
    parser.add_argument('--probe', action='store_true',
                        help='Print metadata and exit')
    try:
        from charsets import CHAR_SETS as _CS
        _cs_choices = list(_CS.keys())
    except Exception:
        _cs_choices = ['standard']
    parser.add_argument('-w', '--width', type=int,
                        help='live mode only: ASCII width (default: auto from terminal)')
    parser.add_argument('-c', '--charset', choices=_cs_choices, default='standard',
                        help='live mode only: character set (default: standard)')
    parser.add_argument('--fps', type=float,
                        help='live mode only: override source frame rate')
    parser.add_argument('--dither', choices=['off', 'bayer', 'fs'], default='off',
                        help='live mode only: dithering (default: off; D key cycles it)')
    parser.add_argument('--halfblocks', action='store_true',
                        help='live mode only: half-block color rendering (T key toggles)')
    args = parser.parse_args()
    import ascii_converter
    media_exts = (ascii_converter.IMAGE_EXTENSIONS +
                  ascii_converter.VIDEO_EXTENSIONS)
    # .ascii files first; if a folder (or file) has none, fall back to
    # normal images/videos which are played as live ASCII views
    inputs = ascii_common.expand_inputs([args.input_file], ('.ascii',), strict=True)
    if not inputs:
        inputs = ascii_common.expand_inputs([args.input_file], media_exts,
                                            strict=True)
    if not inputs:
        print(f"Error: no .ascii/image/video file found at '{args.input_file}'")
        sys.exit(1)

    use_color = True if (args.color or args.halfblocks) else (
        False if args.no_color else None)

    if args.probe:
        for f in inputs:
            if f.lower().endswith('.ascii'):
                print(ascii_common.probe(f))
            else:
                try:
                    s = LiveVideoSource(f, width=args.width,
                                        char_set_name=args.charset,
                                        color=bool(args.color) or args.halfblocks,
                                        fps_override=args.fps,
                                        dither=args.dither,
                                        halfblocks=args.halfblocks)
                    print(f"File: {f}\nFrames: {s.count}  FPS: {s.fps:.2f}  "
                          f"Live ASCII view at {s.width}x{s.height} "
                          f"(charset {s.char_set_name})")
                    s.close()
                except (ValueError, ImportError) as e:
                    print(f"File: {f}\nError: {e}")
            print()
        return

    def build_player(path):
        """Player for one playlist item: .ascii file or live media."""
        if path.lower().endswith('.ascii'):
            start_frame = 0
            try:
                probe_meta = ascii_common.load_ascii(path)
                fps = float(probe_meta.metadata.get('fps', 30.0)) or 30.0
                if args.start:
                    kind, val = args.start
                    start_frame = int(val) if kind == 'frame' else max(0, int(val * fps))
            except Exception:
                pass
            return ASCIIVideoPlayer(path, file_repeat, use_color=use_color,
                                    start_frame=start_frame,
                                    follow=args.follow)
        try:
            src = LiveVideoSource(path, width=args.width,
                                  char_set_name=args.charset,
                                  color=bool(args.color) or args.halfblocks,
                                  fps_override=args.fps, dither=args.dither,
                                  halfblocks=args.halfblocks)
        except (ValueError, ImportError) as e:
            print(f"Skipping '{os.path.basename(path)}': {e}")
            return None
        start_frame = 0
        if args.start:
            kind, val = args.start
            start_frame = int(val) if kind == 'frame' else max(0, int(val * src.fps))
        print(f"Live ASCII view: {os.path.basename(path)} {src.status_line()} "
              f"@ {src.fps:.2f} fps")
        is_image = path.lower().endswith(ascii_converter.IMAGE_EXTENSIONS)
        return ASCIIVideoPlayer(path, file_repeat, use_color=use_color,
                                start_frame=start_frame, source=src,
                                audio_override=None if is_image else path)

    # Looping: a single file loops by default; a folder cycles its list
    # 1=>2=>3=>1=>2... (--no-repeat: one pass; --repeat: force looping)
    if args.repeat is None:
        file_repeat = len(inputs) == 1
        playlist_repeat = len(inputs) > 1
    else:
        file_repeat = playlist_repeat = args.repeat

    old_settings = None
    try:
        import tty, termios
        old_settings = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())
    except Exception:
        pass
    try:
        idx = 0
        total = len(inputs)
        while 0 <= idx < total:
            input_file = inputs[idx]
            if total > 1:
                print(f"\n=== [{idx + 1}/{total}] {os.path.basename(input_file)} "
                      f"(PgUp/PgDn switch, Q quits all) ===")
            player = build_player(input_file)
            if player is None:
                idx += 1
                continue
            player.playlist_len = total
            try:
                player.play()
            except KeyboardInterrupt:
                print("\nPlayback stopped.")
                break
            if player.quit_all:
                break
            idx += player.skip if player.skip else 1
            if idx >= total:
                if playlist_repeat:
                    idx = 0
                else:
                    break
            idx = max(idx, 0)
    finally:
        if old_settings:
            try:
                import termios
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
            except Exception:
                pass


if __name__ == "__main__":
    main()
