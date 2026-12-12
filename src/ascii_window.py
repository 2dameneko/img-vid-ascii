"""ascii_window — real-time ASCII viewer in its own GUI window.

Plays videos/images (live conversion) and .ascii files inside a native
window instead of the terminal, with the same hotkeys as the console
player: SPACE pause, J/K or <-/-> seek, C color, N charset, D dither,
T half-blocks, S smooth, +/- internal ASCII resolution (zoom for .ascii
files), W .ascii / V .mp4 / G/P/R frame exports, PgUp/PgDn switch file,
F1 help, Q/Esc quit. Loops by default; a folder input cycles its list.

Usage:  asciiwin video.mp4 | folder\\ | file.ascii
        python src/ascii_window.py            (asks for a file)
"""
import os
import re
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ascii_common
from ascii_player import LiveVideoSource, ASCIIVideoPlayer
from charsets import CHAR_SETS, DEFAULT_CHAR_SET

HELP = ("SPACE/dbl-click pause | J/K or <-/-> seek | C color | N charset | "
        "D dither | T half-blocks | S smooth | +/- resolution | wheel zoom | "
        "W .ascii | V .mp4 | G/P/R frame exports | PgUp/PgDn file | Q/Esc quit")

SLIDE_SECONDS = 2.5          # per-image dwell in a folder slideshow
_SEEK_KEYS = {'j': -1, 'J': -1, 'Left': -1, 'k': 1, 'K': 1, 'Right': 1}
_FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "CascadiaCode.ttf")


# ------------------------------------------------------------------ render


class WindowRenderer:
    """ASCII (text + palette colors) -> BGR image via a glyph atlas.

    Glyph mode: per-character tiles tinted by the cell color.
    Half-block mode: two solid color rows per text row (no glyphs needed).
    Glyph tiles are rasterized at the requested cell size, so the picture
    stays crisp at any window size (atlas cached per charset + cell size).
    """

    def __init__(self):
        self._atlases = {}
        self._palette = None

    def _palette_bgr(self):
        if self._palette is None:
            self._palette = ascii_common.palette_rgb_bgr()
        return self._palette

    def atlas(self, charset_name, cw, ch):
        """(tiles, char->row) for a charset at cell size cw x ch."""
        key = (charset_name, cw, ch)
        if key in self._atlases:
            return self._atlases[key]
        from PIL import Image, ImageDraw, ImageFont
        chars = CHAR_SETS.get(charset_name,
                              CHAR_SETS[DEFAULT_CHAR_SET])['chars']
        chars = sorted(set(chars) | {' '}, key=ord)
        try:
            font = ImageFont.truetype(_FONT, max(6, int(ch * 0.85)))
        except OSError:
            font = ImageFont.load_default()
        tiles = np.zeros((len(chars), ch, cw, 3), np.uint8)
        charmap = {}
        for i, ch_arr in enumerate(chars):
            charmap[ch_arr] = i
            if ch_arr == ' ':
                continue
            img = Image.new('RGB', (cw, ch))
            draw = ImageDraw.Draw(img)
            bbox = font.getbbox(ch_arr)
            w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text((max(0, (cw - w) // 2 - bbox[0]),
                       max(0, (ch - h) // 2 - bbox[1])),
                      ch_arr, font=font, fill=(255, 255, 255))
            tiles[i] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        self._atlases[key] = (tiles, charmap)
        return self._atlases[key]

    def render(self, text, colors=None, charset_name='standard',
               halfblocks=False, color_height=None, cw=10, ch=20):
        lines = text.split('\n')
        h = len(lines)
        w = max((len(l) for l in lines), default=1) or 1
        if halfblocks and colors:
            pal = self._palette_bgr()
            n = color_height or 2 * h
            grid = np.frombuffer(colors, np.uint8).reshape(n, -1)
            grid = pal[grid[:, :w]]                       # (2h, w, 3) BGR
            rows = np.repeat(grid, max(2, ch // 2), axis=0)
            return np.ascontiguousarray(np.repeat(rows, cw, axis=1))
        tiles, charmap = self.atlas(charset_name, cw, ch)
        lut = self._lut(charset_name, charmap)
        # text -> uint16 code points (all charset chars are BMP), padded
        ucs = np.full(h * w, 32, np.uint16)
        for i, line in enumerate(lines):
            if line:
                ucs[i * w:i * w + len(line)] = np.frombuffer(
                    line.encode('utf-16-le'), np.uint16)
        cell_grid = None
        if colors is not None and len(colors) >= w * h:
            pal = self._palette_bgr()
            cell_grid = pal[np.frombuffer(colors[:w * h], np.uint8)
                            .reshape(h, w)].astype(np.float32)
        tiles_f = tiles if cell_grid is None else tiles.astype(np.float32)
        img = tiles_f[lut[ucs]].reshape(h, w, ch, cw, 3)
        if cell_grid is not None:
            img *= cell_grid[:, :, None, None, :] * (1.0 / 255.0)
            img = img.astype(np.uint8)
        return np.ascontiguousarray(
            img.transpose(0, 2, 1, 3, 4).reshape(h * ch, w * cw, 3))

    def _lut(self, charset_name, charmap):
        """ord(char) -> atlas row lookup table (cached with the atlas)."""
        key = ('lut', charset_name, id(charmap))
        lut = self._atlases.get(key)
        if lut is None:
            lut = np.zeros(65536, np.int64)
            space = charmap[' ']
            lut[:] = space                       # unknown chars -> space
            for ch_arr, row in charmap.items():
                lut[ord(ch_arr)] = row
            self._atlases[key] = lut
        return lut


# ------------------------------------------------------------------ stdout


class GuiStatusWriter:
    """sys.stdout/stderr for pythonw: strip ANSI, show the newest line in
    the status bar (export progress becomes visible without a console)."""

    _ANSI = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')

    def __init__(self, post):
        self._post = post
        self._buf = ''

    def write(self, s):
        self._buf += s.replace('\r', '\n')
        if '\n' not in self._buf:
            return len(s)
        done, _, self._buf = self._buf.rpartition('\n')
        for ln in reversed(done.split('\n')):
            ln = self._ANSI.sub('', ln).strip()
            if ln:
                self._post(ln)
                break
        return len(s)

    def flush(self):
        pass


# ------------------------------------------------------------------ app


class GuiCanvasMixin:
    """Shared Tk plumbing for the GUI apps (window viewer, desktop mirror):
    blitting a BGR image onto the canvas centered, and posting status-bar
    messages from any thread. Expects root/canvas/status/_photo/ImageTk."""

    def _canvas_img(self, bgr):
        from PIL import Image
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._photo = self.ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete('all')
        self.canvas.create_image(self.canvas.winfo_width() // 2,
                                 self.canvas.winfo_height() // 2,
                                 image=self._photo)

    def post_status(self, msg):
        """Thread-safe status-bar update (also used by GuiStatusWriter)."""
        try:
            self.root.after(0, lambda: self.status.config(text=msg))
        except Exception:
            pass


class AsciiWindowApp(GuiCanvasMixin):
    def __init__(self, root, items, opts):
        import tkinter as tk
        from PIL import ImageTk
        self.tk = tk
        self.ImageTk = ImageTk
        self.root = root
        self.opts = opts
        self.items = list(items)
        self.idx = 0
        self.paused = False
        self.zoom = 1.0            # display zoom for .ascii files
        self.busy = False          # export running: clock frozen, image held
        self._photo = None
        self._t0 = time.time()
        self._anchor_pos = 0       # playback clock rebasing, as in the player
        self._slide_t = 0.0
        self._last_key = None      # frame cache to skip redundant redraws
        self.renderer = WindowRenderer()
        self.player = None         # ASCIIVideoPlayer helper (audio + exports)
        self.source = None
        self.is_file = False
        self._fps = 30.0

        root.title("ASCII Window")
        root.geometry("1000x640")
        root.minsize(320, 200)
        root.configure(bg='black')
        self.canvas = tk.Canvas(root, bg='black', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.status = tk.Label(root, text=HELP, anchor='w', fg='#999',
                               bg='#101010')
        self.status.pack(fill='x', side='bottom')

        binds = [
            ('<space>', self._k_pause), ('<Double-Button-1>', self._k_pause),
            ('<Left>', lambda e: self._k_seek(-1)),
            ('<Right>', lambda e: self._k_seek(+1)),
            ('<KeyPress-j>', lambda e: self._k_seek(-1)),
            ('<KeyPress-J>', lambda e: self._k_seek(-1)),
            ('<KeyPress-k>', lambda e: self._k_seek(+1)),
            ('<KeyPress-K>', lambda e: self._k_seek(+1)),
            ('<KeyPress-c>', self._k_mode), ('<KeyPress-n>', self._k_mode),
            ('<KeyPress-d>', self._k_mode), ('<KeyPress-t>', self._k_mode),
            ('<KeyPress-s>', self._k_mode),
            ('<KeyPress-w>', self._k_save), ('<KeyPress-v>', self._k_save),
            ('<KeyPress-g>', self._k_save), ('<KeyPress-p>', self._k_save),
            ('<KeyPress-r>', self._k_save),
            ('<KeyPress-h>', self._k_help), ('<KeyPress-F1>', self._k_help),
            ('<KeyPress-equal>', self._k_bigger),
            ('<KeyPress-plus>', self._k_bigger),
            ('<KeyPress-minus>', self._k_smaller),
            ('<KeyPress-underscore>', self._k_smaller),
            ('<Prior>', lambda e: self._jump(-1)),
            ('<Next>', lambda e: self._jump(+1)),
            ('<KeyPress-q>', self.quit), ('<KeyPress-Escape>', self.quit),
            ('<Configure>', self._on_resize),
            ('<MouseWheel>', self._k_wheel),
        ]
        for seq, fn in binds:
            root.bind(seq, fn)
        self._make_menu()

        self.load_item(0)
        self.root.after(15, self._tick)

    # ------------------------------------------------------------ setup

    def _make_menu(self):
        import tkinter as tk
        menubar = tk.Menu(self.root)
        filemenu = tk.Menu(menubar, tearoff=0)
        filemenu.add_command(label="Open file…", command=self._open_file)
        filemenu.add_command(label="Open folder…", command=self._open_folder)
        filemenu.add_separator()
        filemenu.add_command(label="Exit", command=self.quit)
        menubar.add_cascade(label="File", menu=filemenu)
        self.root.config(menu=menubar)

    def _open_file(self):
        from tkinter import filedialog
        p = filedialog.askopenfilename(title="Open media / .ascii")
        if p:
            self.items, self.idx = [p], -1
            self.load_item(0)

    def _open_folder(self):
        from tkinter import filedialog
        d = filedialog.askdirectory(title="Open folder")
        if d:
            items = resolve_items(d)
            if items:
                self.items, self.idx = items, -1
                self.load_item(0)

    def load_item(self, idx, _tries=0):
        if self.player:
            self.player.stop_audio_playback()
            close = getattr(self.source, 'close', None)
            if close:
                try:
                    close()
                except Exception:
                    pass
        self.idx = idx % len(self.items)
        path = self.items[self.idx]
        o = self.opts
        self.is_file = path.lower().endswith('.ascii')
        helper = None
        try:
            if self.is_file:
                helper = ASCIIVideoPlayer(path)
                try:
                    ascii_file, helper.audio_file = helper.extract_files()
                except Exception:
                    ascii_file = path
                self.source = helper.open_source(ascii_file)
            else:
                cw = self.canvas.winfo_width()
                cw = cw if cw > 80 else 960
                width = o.get('width') or max(40, min(320, (cw - 16) // 10))
                self.source = LiveVideoSource(
                    path, width=width, char_set_name=o['charset'],
                    color=bool(o['color']) or bool(o['halfblocks']),
                    fps_override=o['fps'], dither=o['dither'],
                    halfblocks=o['halfblocks'])
                is_image = path.lower().endswith(
                    _image_exts())
                helper = ASCIIVideoPlayer(
                    path, source=self.source,
                    audio_override=None if is_image else path)
        except Exception as e:
            self.post_status(f"Cannot open {os.path.basename(path)}: {e}")
            self.source = None
            if _tries + 1 < len(self.items):
                self.load_item(idx + 1, _tries + 1)   # skip broken item
            return
        self.player = helper
        self._fps = float(self.source.metadata.get('fps', 30.0)) or 30.0
        self.paused = False
        self._last_key = None
        self._anchor(0)
        self._slide_t = time.time()
        if self.source.metadata.get('has_audio') and helper.audio_file:
            helper.play_audio(0)
        self.root.title(f"ASCII Window — [{self.idx + 1}/{len(self.items)}] "
                        f"{os.path.basename(path)}")
        self._set_status()

    # ------------------------------------------------------------ clock

    def _anchor(self, pos):
        self._anchor_pos = pos
        self._t0 = time.time() - (pos / self._fps if self._fps > 0 else 0)

    def _pos(self):
        return int((time.time() - self._t0) * self._fps)

    # ------------------------------------------------------------ loop

    def _tick(self):
        try:
            if not self.busy and self.source is not None:
                count = self.source.count
                if count <= 1:
                    multi = len(self.items) > 1
                    if multi and (time.time() - self._slide_t
                                  >= SLIDE_SECONDS):
                        self._advance()
                    else:
                        self._draw(0)
                else:
                    frame = self._anchor_pos if self.paused else self._pos()
                    if frame >= count:
                        self._advance()
                    else:
                        self._draw(frame)
        finally:
            self.root.after(15, self._tick)

    def _advance(self):
        """End of an item: next file (folder loops), or loop the single one."""
        multi = len(self.items) > 1
        repeat = True if self.opts['repeat'] is None else self.opts['repeat']
        if not repeat and self.idx + 1 >= len(self.items):
            self.quit()
            return
        self.load_item(self.idx + 1 if multi else 0)

    def _draw(self, i):
        src = self.source
        cw_px = max(160, self.canvas.winfo_width())
        ch_px = max(120, self.canvas.winfo_height())
        halfblocks = getattr(src, 'halfblocks', False)
        charset = getattr(src, 'char_set_name', None) \
            or src.metadata.get('char_set', DEFAULT_CHAR_SET)
        mode = (id(src), src.width, src.height, charset,
                getattr(src, 'has_color', False), halfblocks, cw_px, ch_px,
                self.zoom)
        if self._last_key == (mode, i):
            return
        self._last_key = (mode, i)

        text, colors = src.frame(i)
        rows = text.count('\n') + 1
        if self.is_file:
            # file renders at a fixed cell size; +/- and wheel zoom
            base_w = max(4, cw_px / (src.width or 1) * self.zoom)
            base_h = max(8, ch_px / (rows or 1) * self.zoom)
            ch = max(10, min(80, int(min(base_h, base_w * 2))))
            cw = max(5, ch // 2)
        else:
            ch = max(10, min(80, min(ch_px // rows, 2 * cw_px // max(1, src.width))))
            cw = max(5, ch // 2)
        img = self.renderer.render(text, colors, charset, halfblocks,
                                   getattr(src, 'color_height', None), cw, ch)
        scale = min(cw_px / img.shape[1], ch_px / img.shape[0])
        if self.is_file:
            scale *= self.zoom
        scale = max(0.05, min(scale, 4.0))
        size = (max(1, int(img.shape[1] * scale)),
                max(1, int(img.shape[0] * scale)))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        resized = cv2.resize(img, size, interpolation=interp)
        self._canvas_img(resized)

    # ------------------------------------------------------------ status

    def _set_status(self):
        src = self.source
        if src is None:
            return
        if self.is_file:
            m = src.metadata
            mode = (f"file {m.get('width')}x{m.get('height')}"
                    + (" color" if src.has_color else "")
                    + (" half" if src.halfblocks else ""))
            if abs(self.zoom - 1) > 1e-6:
                mode += f" [{self.zoom:.1f}x]"
        else:
            mode = src.status_line()
        pos = min(self._anchor_pos if self.paused else self._pos(),
                  src.count - 1)
        state = "PAUSED" if self.paused else "play"
        self.status.config(text=f"[{state}] {pos + 1}/{src.count} | {mode} | "
                                f"{self._fps:.1f} fps | {HELP}")

    def _redraw_now(self):
        if self.source is not None:
            self._last_key = None
            pos = min(self._anchor_pos if self.paused else self._pos(),
                      max(0, self.source.count - 1))
            self._draw(max(0, pos))
        self._set_status()

    # ------------------------------------------------------------ keys

    def _k_pause(self, _e=None):
        if self.source is None or self.source.count <= 1:
            return
        self.paused = not self.paused
        if self.paused:
            self._anchor(self._pos())
            self.player.stop_audio_playback()
        else:
            self._anchor(self._anchor_pos)
            self.player.play_audio(self._anchor_pos / self._fps
                                   if self._fps > 0 else 0)
        self._set_status()

    def _k_seek(self, direction):
        if self.source is None or self.source.count <= 1:
            return
        pos = max(0, min(self._anchor_pos + direction * int(self._fps * 3),
                         self.source.count - 1))
        self._anchor(pos)
        self._redraw_now()
        if self.player.audio_file and not self.paused:
            self.player.stop_audio_playback()
            self.player.play_audio(pos / self._fps if self._fps > 0 else 0)

    def _k_mode(self, event):
        if self.is_file:
            self._set_status("Modes are baked into the .ascii file "
                             "(convert with img2ascii flags instead)")
            return
        key = event.char.lower()
        {'c': self.source.toggle_color, 'n': self.source.cycle_charset,
         'd': self.source.cycle_dither, 't': self.source.toggle_halfblocks,
         's': self.source.toggle_smooth}[key]()
        self._redraw_now()

    def _k_bigger(self, _e=None):
        self._resize(+10)

    def _k_smaller(self, _e=None):
        self._resize(-10)

    def _resize(self, delta):
        """+/-: internal ASCII resolution (live) or display zoom (.ascii)."""
        if self.is_file:
            self.zoom = max(0.2, min(8.0, self.zoom
                                     + (0.1 if delta > 0 else -0.1)))
        else:
            src = self.source
            w = max(20, min(500, src.width + delta))
            h = max(2, min(240, int(w / src._aspect / 2)))
            if (w, h) != (src.width, src.height):
                src.width, src.height = w, h
                src._changed()
        self._redraw_now()

    def _k_wheel(self, event):
        if self.is_file:
            self.zoom = max(0.2, min(8.0,
                                     self.zoom * (1.1 if event.delta > 0
                                                  else 1 / 1.1)))
            self._redraw_now()
        elif event.delta > 0:
            self._resize(+10)
        else:
            self._resize(-10)

    def _k_save(self, event):
        if self.busy or self.player is None or self.source is None:
            return
        key = event.char.lower()
        if key == 'w' and self.is_file:
            self._set_status("Already a .ascii file (press V to render a .mp4)")
            return
        self.player._last_shown_frame = self._anchor_pos
        self.player.paused = self.paused
        self.busy = True           # freezes the tick: source is export-only
        self._anchor(self._anchor_pos)
        self.post_status(f"Exporting '{key}'… progress in the status bar")

        def run():
            try:
                ok = self.player._export_key(key)
                msg = "Export done" if ok else f"Unknown export key '{key}'"
            except Exception as e:
                msg = f"Export failed: {e}"
            self.post_status(msg)
            self.root.after(0, self._export_done)
        threading.Thread(target=run, daemon=True).start()

    def _export_done(self):
        self.busy = False
        self.player.paused = False
        if not self.paused and self.source is not None \
                and self.source.count > 1:
            self._anchor(self._anchor_pos)    # clock was frozen, not paused
        self._redraw_now()

    def _k_help(self, _e=None):
        self._set_status(HELP)

    def _jump(self, d):
        if len(self.items) > 1 and not self.busy:
            self.load_item(self.idx + d)

    def _on_resize(self, _e=None):
        if self.source is not None and not self.busy:
            self._redraw_now()

    def quit(self, _e=None):
        try:
            self.player.stop_audio_playback()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass


def _image_exts():
    import ascii_converter
    return ascii_converter.IMAGE_EXTENSIONS


def resolve_items(path):
    """.ascii files first; otherwise images/videos (live-view fallback)."""
    import ascii_converter
    media = ascii_converter.IMAGE_EXTENSIONS + ascii_converter.VIDEO_EXTENSIONS
    items = ascii_common.expand_inputs([path], ('.ascii',), strict=True)
    if not items:
        items = ascii_common.expand_inputs([path], media, strict=True)
    return items


def parse_args(argv=None):
    p = ascii_common.FullHelpArgumentParser(
        description='Real-time ASCII viewer in a GUI window')
    p.add_argument('input_file', nargs='?',
                   help='video/image/.ascii file or folder (asks if omitted)')
    p.add_argument('--repeat', action='store_true', default=None)
    p.add_argument('--no-repeat', action='store_false', dest='repeat')
    ascii_common.add_ascii_mode_args(
        p, width_help='initial internal ASCII width (chars)')
    p.add_argument('--fps', type=float)
    return p.parse_args(argv)


def main(argv=None):
    ascii_common.setup_console()
    args = parse_args(argv)
    items = None
    if args.input_file:
        items = resolve_items(args.input_file)
        if not items:
            msg = f"Error: no media/.ascii found at '{args.input_file}'"
            print(msg)
            try:                                  # pythonw: no console to see
                import tkinter.messagebox as mb
                mb.showerror("ASCII Window", msg)
            except Exception:
                pass
            sys.exit(1)

    import tkinter as tk
    root = tk.Tk()
    if items is None:
        from tkinter import filedialog
        p = filedialog.askopenfilename(
            title="Open video/image/.ascii (or use File > Open folder…)")
        if not p:
            return
        items = [p]
    opts = dict(width=args.width, charset=args.charset, color=args.color,
                fps=args.fps, dither=args.dither, halfblocks=args.halfblocks,
                repeat=args.repeat)
    app = AsciiWindowApp(root, items, opts)
    # no-console runs (pythonw): route tool output to the status bar
    sys.stdout = GuiStatusWriter(app.post_status)
    sys.stderr = GuiStatusWriter(app.post_status)
    root.mainloop()


if __name__ == '__main__':
    main()
