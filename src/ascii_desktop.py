"""ascii_desktop — mirror the desktop/windows *under the window* in ASCII.

Shows exactly the screen area the window sits on, converted to ASCII in
real time. The picture is *composed* (PrintWindow of the windows above a
background screenshot refreshed every few seconds), so the steady state
hides nothing and the screen never flickers. Drag the window over any
window, video or the desktop and watch it turn to ASCII underneath.

Hotkeys (same family as the players): SPACE freeze frame, C color,
N charset, D dither, T half-blocks, S smooth, +/- internal ASCII
resolution, G/P/R save current frame (.ascii/.png/.txt), A toggle
always-on-top, F1 help, Q/Esc quit.

Usage:  asciidesk            python src/ascii_desktop.py
"""
import ctypes
import os
import sys
import threading
import time

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ascii_common
from ascii_player import ASCIIVideoPlayer
from ascii_window import WindowRenderer, GuiStatusWriter, GuiCanvasMixin
from charsets import CHAR_SETS, DEFAULT_CHAR_SET

IS_WIN = sys.platform == 'win32'

HELP = ("SPACE freeze | C color | N charset | D dither | T half-blocks | "
        "S smooth | +/- resolution | G/P/R frame export | A topmost | "
        "F1 help | Q/Esc quit")

if IS_WIN:
    _user32 = ctypes.windll.user32
    _gdi32 = ctypes.windll.gdi32
    from ctypes import wintypes as wt

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [('biSize', ctypes.c_uint32), ('biWidth', ctypes.c_int32),
                    ('biHeight', ctypes.c_int32), ('biPlanes', ctypes.c_uint16),
                    ('biBitCount', ctypes.c_uint16),
                    ('biCompression', ctypes.c_uint32),
                    ('biSizeImage', ctypes.c_uint32),
                    ('biXPelsPerMeter', ctypes.c_int32),
                    ('biYPelsPerMeter', ctypes.c_int32),
                    ('biClrUsed', ctypes.c_uint32),
                    ('biClrImportant', ctypes.c_uint32)]

    SW_HIDE, SW_SHOWNA = 0, 8
    SRCCOPY, CAPTUREBLT = 0x00CC0020, 0x40000000

    # A DPI-unaware python process sees window/Tk coordinates divided by
    # the system display scaling (e.g. 150%), but BitBlt of the screen DC
    # reads RAW physical pixels. Grabbing a window rect therefore framed a
    # 1.5x larger area of the desktop. grab() maps virtual -> raw space
    # through this ratio (measured once at startup, see DesktopApp).
    _grab_state = {'scale': 1.0}

    def set_grab_scale(scale):
        try:
            s = float(scale)
        except (TypeError, ValueError):
            s = 1.0
        if not (0.25 <= s <= 4.0):
            s = 1.0
        _grab_state['scale'] = s

    class _RECT(ctypes.Structure):
        _fields_ = [('left', ctypes.c_long), ('top', ctypes.c_long),
                    ('right', ctypes.c_long), ('bottom', ctypes.c_long)]

    def window_rect(hwnd):
        """Physical-pixel rect of a window (DPI-proof, unlike Tk coords)."""
        r = _RECT()
        if not _user32.GetWindowRect(hwnd, ctypes.byref(r)):
            return None
        return r.left, r.top, r.right - r.left, r.bottom - r.top

    class ScreenGrabber:
        """GDI BitBlt capture of one rect, reusing DC/bitmap/buffer."""

        def __init__(self):
            self._mem = self._bmp = self._old = None
            self._w = self._h = 0
            self._buf = None

        def grab(self, x, y, w, h):
            """(h, w, 3) BGR uint8 of the given VIRTUAL-space rect, or None.

            The screen DC itself is raw physical pixels on scaled displays,
            so the rect is scaled up, grabbed and downsampled back."""
            s = _grab_state['scale']
            rx, ry = int(round(x * s)), int(round(y * s))
            rw, rh = max(1, int(round(w * s))), max(1, int(round(h * s)))
            hdc = _user32.GetDC(None)
            try:
                if (rw, rh) != (self._w, self._h) or self._mem is None:
                    self.close()
                    self._mem = _gdi32.CreateCompatibleDC(hdc)
                    self._bmp = _gdi32.CreateCompatibleBitmap(hdc, rw, rh)
                    self._old = _gdi32.SelectObject(self._mem, self._bmp)
                    self._w, self._h = rw, rh
                    self._buf = (ctypes.c_byte * (rw * rh * 4))()
                if not _gdi32.BitBlt(self._mem, 0, 0, rw, rh, hdc, rx, ry,
                                     SRCCOPY | CAPTUREBLT):
                    return None
                bi = _BITMAPINFOHEADER()
                bi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
                bi.biWidth, bi.biHeight = rw, -rh      # top-down rows
                bi.biPlanes, bi.biBitCount = 1, 32
                if not _gdi32.GetDIBits(self._mem, self._bmp, 0, rh, self._buf,
                                        ctypes.byref(bi), 0):
                    return None
                arr = np.frombuffer(self._buf, np.uint8,
                                    count=rw * rh * 4).reshape(
                    rh, rw, 4)[:, :, :3]
                if (rw, rh) != (w, h):
                    arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA)
                return np.ascontiguousarray(arr)       # BGRA -> BGR
            finally:
                _user32.ReleaseDC(None, hdc)

        def close(self):
            if self._old is not None:
                _gdi32.SelectObject(self._mem, self._old)
                self._old = None
            if self._bmp is not None:
                _gdi32.DeleteObject(self._bmp)
                self._bmp = None
            if self._mem is not None:
                _gdi32.DeleteDC(self._mem)
                self._mem = None

    def grab_screen(x, y, w, h):
        return ScreenGrabber().grab(x, y, w, h)

    def screen_bounds():
        SM_X, SM_Y, SM_W, SM_H = 76, 77, 78, 79      # virtual screen metrics
        return (_user32.GetSystemMetrics(SM_X), _user32.GetSystemMetrics(SM_Y),
                _user32.GetSystemMetrics(SM_W), _user32.GetSystemMetrics(SM_H))

    _PW_RENDERFULLCONTENT = 2
    _ENUM_PROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    class ScreenComposer:
        """Flicker-free capture of the area under the mirror window.

        The screen is *composed*, not photographed: a screenshot-style base
        is grabbed (window hidden for ONE BitBlt) only every few seconds /
        when the window leaves that cached area, and every window standing
        above the base is PrintWindow'd per frame in z-order
        (PW_RENDERFULLCONTENT, so GPU/Electron content works). Progman and
        WorkerW are NOT printed: their DWM surfaces contain the whole
        multi-monitor composition (all screens shrunk!), not wallpaper.
        Our own window is skipped from enumeration, so the steady state
        hides nothing and the screen never strobes. --capture screen keeps
        the photograph-style mode that hides on every grab."""

        BASE_TTL = 3.0          # base refresh interval, seconds
        BASE_PAD = 220          # extra margin so window drags don't regrab

        def __init__(self, self_hwnd):
            self.self_hwnd = self_hwnd or 0
            pid = wt.DWORD()
            _user32.GetWindowThreadProcessId(self.self_hwnd, ctypes.byref(pid))
            self._pid = pid.value
            self._grabber = ScreenGrabber()
            self._base_arr = None
            self._base_rect = None                  # screen rect of _base_arr
            self._base_t = 0.0
            self._buf = None                        # reusable GetDIBits buffer
            self._no_offset = set()                 # hwnds ignoring DC offsets
            self._pw_sig = {}                       # hwnd -> last surface avg
            self._full_mem = self._full_bmp = self._full_old = None
            self._full_size = (0, 0)

        # ---- base layer: real pixels of the area, refreshed rarely

        def _base(self, rect):
            """Screenshot of the padded area around rect (window hidden for
            this one BitBlt); also catches windows that refuse PrintWindow."""
            now = time.perf_counter()
            x, y, w, h = rect
            br = self._base_rect
            fresh = (self._base_arr is not None
                     and now - self._base_t < self.BASE_TTL
                     and br and br[0] <= x and br[1] <= y
                     and x + w <= br[0] + br[2] and y + h <= br[1] + br[3])
            if not fresh:
                p = self.BASE_PAD
                sx, sy, sw, sh = screen_bounds()
                bx = max(sx, x - p)
                by = max(sy, y - p)
                bx2 = min(sx + sw, x + w + p)
                by2 = min(sy + sh, y + h + p)
                bw, bh = bx2 - bx, by2 - by
                arr = None
                if bw >= 8 and bh >= 8:
                    if IS_WIN and self.self_hwnd:
                        _user32.ShowWindow(self.self_hwnd, SW_HIDE)
                        try:
                            # DWM needs a frame or two to repaint the area
                            # the hidden window covered; grabbing earlier
                            # bakes our own pixels into the base (that is
                            # how the mirror used to show ITSELF).
                            time.sleep(0.12)
                            arr = self._grabber.grab(bx, by, bw, bh)
                        finally:
                            _user32.ShowWindow(self.self_hwnd, SW_SHOWNA)
                    else:
                        arr = self._grabber.grab(bx, by, bw, bh)
                if arr is not None:
                    self._base_arr, self._base_rect = arr, (bx, by, bw, bh)
                    self._base_t = now
                    br = self._base_rect
            if self._base_arr is None or br is None:
                return np.full((h, w, 3), 24, np.uint8)
            return self._base_arr[y - br[1]:y - br[1] + h,
                                  x - br[0]:x - br[0] + w].copy()

        # ---- GDI helpers

        def _dib(self, mem, bmp, w, h, y0=0, rows=None):
            rows = rows or h
            need = w * rows * 4
            if self._buf is None or len(self._buf) < need:
                self._buf = (ctypes.c_byte * need)()

            class BIH(ctypes.Structure):
                _fields_ = [('s', ctypes.c_uint32), ('W', ctypes.c_int32),
                            ('H', ctypes.c_int32), ('p', ctypes.c_uint16),
                            ('b', ctypes.c_uint16), ('c', ctypes.c_uint32),
                            ('i', ctypes.c_uint32), ('x', ctypes.c_int32),
                            ('y', ctypes.c_int32), ('u', ctypes.c_uint32),
                            ('m', ctypes.c_uint32)]
            bi = BIH()
            bi.s = ctypes.sizeof(BIH)
            bi.W, bi.H, bi.p, bi.b = w, -rows, 1, 32
            if not _gdi32.GetDIBits(mem, bmp, y0, rows, self._buf,
                                    ctypes.byref(bi), 0):
                return None
            return np.frombuffer(self._buf, np.uint8,
                                 count=rows * w * 4).reshape(
                rows, w, 4)[:, :, :3].copy()

        def _print_full(self, hwnd, wr):
            """PrintWindow whole window -> BGR array (reused bitmap)."""
            _, _, w, h = wr
            if w < 1 or h < 1 or w * h > 40_000_000:
                return None
            if (w, h) != self._full_size or self._full_mem is None:
                if self._full_old is not None:
                    _gdi32.SelectObject(self._full_mem, self._full_old)
                if self._full_bmp is not None:
                    _gdi32.DeleteObject(self._full_bmp)
                if self._full_mem is not None:
                    _gdi32.DeleteDC(self._full_mem)
                hdc = _user32.GetDC(None)
                self._full_mem = _gdi32.CreateCompatibleDC(hdc)
                self._full_bmp = _gdi32.CreateCompatibleBitmap(hdc, w, h)
                self._full_old = _gdi32.SelectObject(self._full_mem,
                                                     self._full_bmp)
                _user32.ReleaseDC(None, hdc)
                self._full_size = (w, h)
            if not _user32.PrintWindow(hwnd, self._full_mem,
                                       _PW_RENDERFULLCONTENT):
                return None
            return self._dib(self._full_mem, self._full_bmp, w, h)

        def _print_crop(self, hwnd, wr, inter):
            """Window pixels of `inter` (screen coords) -> BGR array."""
            ix, iy, iw, ih = inter
            if iw < 1 or ih < 1:
                return None
            hdc = _user32.GetDC(None)
            try:
                mem = _gdi32.CreateCompatibleDC(hdc)
                bmp = _gdi32.CreateCompatibleBitmap(hdc, iw, ih)
                old = _gdi32.SelectObject(mem, bmp)
                try:
                    if hwnd not in self._no_offset:
                        _gdi32.SetWindowOrgEx(mem, ix - wr[0], iy - wr[1],
                                              None)
                    if not _user32.PrintWindow(hwnd, mem, _PW_RENDERFULLCONTENT):
                        return None
                    arr = self._dib(mem, bmp, iw, ih)
                    if (arr is not None and arr.std() < 2.0
                            and hwnd not in self._no_offset):
                        # blank: this window ignores the DC offset (or has no
                        # redirection surface) -> use full captures for it
                        self._no_offset.add(hwnd)
                        return None
                    return arr
                finally:
                    _gdi32.SelectObject(mem, old)
                    _gdi32.DeleteObject(bmp)
                    _gdi32.DeleteDC(mem)
            finally:
                _user32.ReleaseDC(None, hdc)

        def _windows_over(self, rect):
            """Top-level windows intersecting rect, z-order top->bottom
            (EnumWindows callback order). Minimized / cloaked / wallpaper
            hosts / own-process windows are filtered out."""
            sx, sy, sw, sh = rect
            hits = []

            def cb(hwnd, _):
                hwn = int(hwnd)
                if hwn == self.self_hwnd or not _user32.IsWindowVisible(hwnd):
                    return True
                if _user32.IsIconic(hwnd):
                    return True      # minimized: rect is the restored bounds,
                                     # but nothing of it shows on screen
                pid = wt.DWORD()
                _user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                if pid.value == self._pid:
                    return True
                cls = ctypes.create_unicode_buffer(16)
                _user32.GetClassNameW(hwnd, cls, 16)
                if cls.value in ('Progman', 'WorkerW',
                                 'TopLevelWindowForOverflowXamlIsland'):
                    return True      # wallpaper hosts: their DWM surface is
                                     # the WHOLE desktop, not own pixels
                cloaked = wt.DWORD(0)
                try:
                    if ctypes.windll.dwmapi.DwmGetWindowAttribute(
                            hwnd, 14, ctypes.byref(cloaked),
                            ctypes.sizeof(cloaked)) == 0 and cloaked.value:
                        return True
                except Exception:
                    pass
                r = window_rect(hwnd)
                if not r or r[2] < 2 or r[3] < 2:
                    return True
                if r[0] >= sx + sw or r[2] + r[0] <= sx \
                        or r[1] >= sy + sh or r[3] + r[1] <= sy:
                    return True
                hits.append((hwn, r))
                return True
            _user32.EnumWindows(_ENUM_PROC(cb), 0)
            return hits

        # ---- main

        def capture(self, rect):
            x, y, w, h = rect
            out = self._base(rect)
            hits = []
            # Collect the top few windows intersecting the rect (z-order
            # top->bottom). Lower covered windows are only dropped once a
            # HIGHER surface proved trusted (pass 1 below) — a stale top
            # surface must not hide the true window underneath.
            for hwn, r in self._windows_over(rect):
                ix = max(x, r[0]); iy = max(y, r[1])
                iw = min(x + w, r[0] + r[2]) - ix
                ih = min(y + h, r[1] + r[3]) - iy
                if iw < 1 or ih < 1:
                    continue
                hits.append((hwn, r, (ix, iy, iw, ih)))
                if len(hits) >= 4:
                    break
            # Pass 1 (top -> bottom): crop each window's visible strip and
            # gate it. Pass 2 (bottom -> top): paint the trusted surfaces,
            # so a higher trusted window wins over a lower one.
            #
            # A PrintWindow surface is trusted only when it matches what is
            # really shown there (the base screenshot, in coarse 8x8
            # blocks). Surfaces of windows parked on another virtual
            # desktop or discarded by DWM freeze / go stale, and would
            # smear ghosts over the mirror. Fast content may briefly
            # disagree after a scene change and re-trusts at the next
            # base refresh (<= BASE_TTL).
            vis = np.zeros((h, w), bool)
            trusted = []
            for hwn, r, inter in hits:             # top -> bottom
                sy, sx = inter[1] - y, inter[0] - x
                ih, iw = inter[3], inter[2]
                if vis[sy:sy + ih, sx:sx + iw].mean() > 0.97:
                    continue                       # trusted window above
                arr = self._print_crop(hwn, r, inter)
                if arr is None and hwn in self._no_offset:
                    full = self._print_full(hwn, r)
                    if full is not None:
                        arr = full[inter[1] - r[1]:inter[1] - r[1] + ih,
                                   inter[0] - r[0]:inter[0] - r[0] + iw]
                        if arr.std() < 2.0:
                            arr = None   # refuses PrintWindow: keep base
                if arr is None:
                    continue
                ca = self._coarse(arr)
                if ca is not None:
                    dst = out[sy:sy + ih, sx:sx + iw]
                    cb = self._coarse(dst)
                    bad = float((np.abs(ca - cb) > 60).mean())
                    # A surface that keeps changing is live content (video):
                    # trust it even when it no longer matches the base.
                    sig = float(arr[::16, ::16].mean())
                    prev = self._pw_sig.get(hwn)
                    self._pw_sig[hwn] = sig
                    live = prev is not None and abs(prev - sig) > 0.3
                    if bad > 0.25 and not live:
                        continue                   # stale/occluded surface
                trusted.append((arr, sy, sx, ih, iw))
                vis[sy:sy + ih, sx:sx + iw] = True
            for arr, sy, sx, ih, iw in reversed(trusted):
                out[sy:sy + ih, sx:sx + iw] = arr
            return out

        @staticmethod
        def _coarse(a):
            """8x8-block grayscale means, for coarse layout comparison."""
            g = a.mean(axis=2)
            hh, ww = g.shape[0] // 8, g.shape[1] // 8
            if hh < 1 or ww < 1:
                return None
            return g[:hh * 8, :ww * 8].reshape(hh, 8, ww, 8).mean(axis=(1, 3))

        def close(self):
            if self._full_old is not None:
                _gdi32.SelectObject(self._full_mem, self._full_old)
            if self._full_bmp is not None:
                _gdi32.DeleteObject(self._full_bmp)
            if self._full_mem is not None:
                _gdi32.DeleteDC(self._full_mem)
else:                                                  # fallback path
    SW_HIDE, SW_SHOWNA = 0, 8

    class ScreenGrabber:
        def grab(self, x, y, w, h):
            from PIL import ImageGrab
            img = ImageGrab.grab(bbox=(x, y, x + w, y + h), all_screens=True)
            return np.asarray(img)[:, :, ::-1].copy()  # RGB -> BGR

        def close(self):
            pass

    def grab_screen(x, y, w, h):
        return ScreenGrabber().grab(x, y, w, h)

    def window_rect(hwnd):
        return None                                    # use Tk coords

    def screen_bounds():
        from PIL import ImageGrab
        b = ImageGrab.grab(all_screens=True)
        return 0, 0, b.width, b.height

    class ScreenComposer(ScreenGrabber):
        def __init__(self, self_hwnd=None):
            pass

        def capture(self, rect):
            return self.grab(*rect)


class DesktopSource(ascii_common.LiveModeMixin):
    """LiveVideoSource-compatible source fed by screen grabs (no file):
    frame(i) replays the latest conversion, mode toggles reconfigure the
    next grab. Shared API keeps the ascii_player export helpers usable."""

    def __init__(self, width=140, char_set_name='standard', color=False,
                 dither='off', halfblocks=False, smooth=True):
        import ascii_converter
        self._converter = ascii_converter
        self._charsets = CHAR_SETS
        self._path = os.path.abspath('desktop')       # export name prefix
        self.char_set_name = (char_set_name if char_set_name in CHAR_SETS
                              else DEFAULT_CHAR_SET)
        self._char_set = CHAR_SETS[self.char_set_name]
        self.dither = dither if dither in self.DITHER_MODES else 'off'
        self.smooth = bool(smooth)
        self.has_color = bool(color)
        self.halfblocks = bool(halfblocks)
        if self.halfblocks:
            self.has_color = True
        self.width = max(20, int(width))
        self.height = 2
        self._update_color_height()
        self._last = (' ' * self.width, None)
        self.metadata = {'fps': 0.0, 'width': self.width, 'height': 0,
                         'total_frames': 1, 'char_set': self.char_set_name,
                         'variable_fps': False, 'timestamps': [],
                         'has_audio': False, 'format': 1}

    # -------------------------------------------------- conversion

    def push(self, bgr):
        """Convert a fresh screen grab with the current mode settings."""
        h_px, w_px = bgr.shape[:2]
        aspect = w_px / max(1, h_px)
        self.height = max(2, min(240, int(self.width / aspect / 2)))
        self._update_color_height()
        self._last = self._converter.frame_to_ascii(
            bgr, self.width, self.height, self._char_set,
            color=self.has_color, halfblocks=self.halfblocks,
            dither=self.dither, smooth=self.smooth)
        self.metadata['width'], self.metadata['height'] = \
            self.width, self.height
        self.metadata['total_frames'] = 1
        return self._last

    def _changed(self):
        self.metadata['char_set'] = self.char_set_name
        self._update_color_height()

    def resize(self, delta):
        w = max(20, min(500, self.width + delta))
        if w != self.width:
            self.width = w
            self._changed()

    # -------------------------------------------------- frame access

    def frame(self, i=0):
        return self._last

    def close(self):
        pass


class DesktopApp(GuiCanvasMixin):
    def __init__(self, root, opts):
        import tkinter as tk
        from PIL import ImageTk
        self.ImageTk = ImageTk
        self.root = root
        self.opts = opts
        self.frozen = False
        self.busy = False
        self._photo = None
        self._fps_meas = 0.0
        self._t_prev = time.perf_counter()
        self.renderer = WindowRenderer()
        self.source = DesktopSource(
            width=opts['width'], char_set_name=opts['charset'],
            color=opts['color'], dither=opts['dither'],
            halfblocks=opts['halfblocks'])
        # helper only for the G/P/R export machinery of the player
        self.helper = ASCIIVideoPlayer(self.source._path,
                                       source=self.source,
                                       audio_override=None)
        self.hwnd = None
        if IS_WIN:
            root.update_idletasks()
            self.hwnd = _user32.GetParent(root.winfo_id())
        # 'windows' (default): compose via PrintWindow, zero flicker.
        # 'screen': hide-grab-show photograph (perfect for DRM/exotic
        # windows, but the window blinks once per grab).
        self.capture_mode = opts.get('capture', 'windows')
        self._grabber = (ScreenGrabber() if self.capture_mode == 'screen'
                         else ScreenComposer(self.hwnd))

        root.title("ASCII Desktop — mirrors what is under this window")
        root.geometry("1100x650+120+80")
        root.minsize(300, 200)
        root.configure(bg='black')
        self.canvas = tk.Canvas(root, bg='black', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.status = tk.Label(root, text=HELP, anchor='w', fg='#999',
                               bg='#101010')
        self.status.pack(fill='x', side='bottom')
        if opts.get('topmost', True):
            root.attributes('-topmost', True)

        for seq, fn in [
                ('<space>', self._k_freeze),
                ('<KeyPress-c>', self._k_mode), ('<KeyPress-n>', self._k_mode),
                ('<KeyPress-d>', self._k_mode), ('<KeyPress-t>', self._k_mode),
                ('<KeyPress-s>', self._k_mode),
                ('<KeyPress-g>', self._k_save), ('<KeyPress-p>', self._k_save),
                ('<KeyPress-r>', self._k_save),
                ('<KeyPress-a>', self._k_topmost),
                ('<KeyPress-h>', self._k_help), ('<KeyPress-F1>', self._k_help),
                ('<KeyPress-equal>', lambda e: self._k_res(+10)),
                ('<KeyPress-plus>', lambda e: self._k_res(+10)),
                ('<KeyPress-minus>', lambda e: self._k_res(-10)),
                ('<KeyPress-underscore>', lambda e: self._k_res(-10)),
                ('<KeyPress-q>', self.quit), ('<KeyPress-Escape>', self.quit)]:
            root.bind(seq, fn)
        self._make_menu()
        self.root.after(15, self._tick)
        if IS_WIN:
            self.root.after(350, self._calibrate)

    # ------------------------------------------------------------ grab scale

    def _calibrate(self):
        """Measure the raw-px / virtual-px ratio of the screen DC once.

        A DPI-unaware process on a 150% display gets window rects divided
        by 1.5 while BitBlt reads physical pixels, so a naive grab frames
        a 1.5x wider area (the whole desktop shrinks into the mirror).
        We flash the canvas magenta, grab it in raw space and compare the
        magenta blob size with the Tk client size."""
        try:
            self.frozen = True          # keep the loop off the canvas
            self.canvas.delete('all')
            self.root.update()
            time.sleep(0.15)
            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
            cx, cy = self.root.winfo_rootx(), self.root.winfo_rooty()
            if cw < 80 or ch < 60:
                return
            old = self.canvas.cget('bg')
            self.canvas.configure(bg='#ff00ff')
            self.root.update()
            time.sleep(0.35)
            # raw space is a scaled copy around the same origin: *2 +
            # margin covers any scale in (0.25, 2)
            bx, by = int(cx * 2) - 200, int(cy * 2) - 200
            bw, bh = int(cw * 2) + 400, int(ch * 2) + 400
            sx, sy, sw, sh = screen_bounds()
            bx, by = max(sx, bx), max(sy, by)
            bw = min(bx + bw, sx + sw) - bx
            bh = min(by + bh, sy + sh) - by
            img1 = grab_screen(bx, by, bw, bh)
            _user32.ShowWindow(self.hwnd, SW_HIDE)
            time.sleep(0.12)
            img0 = grab_screen(bx, by, bw, bh)
            _user32.ShowWindow(self.hwnd, SW_SHOWNA)
            self.canvas.configure(bg=old)
            if img1 is None or img0 is None:
                return
            mag = ((img1[:, :, 2].astype(np.int16) > 170)
                   & (img1[:, :, 0].astype(np.int16) > 170)
                   & (img1[:, :, 1].astype(np.int16) < 130)
                   & (np.abs(img1.astype(np.int16) - img0.astype(np.int16))
                      .max(axis=2) > 60))
            ys, xs = np.where(mag)
            if len(xs) < 1000:
                return
            s = max((xs.max() - xs.min() + 1) / cw,
                    (ys.max() - ys.min() + 1) / ch)
            set_grab_scale(s)
        except Exception:
            pass
        finally:
            self.frozen = False

    # ------------------------------------------------------------ capture

    def _window_rect(self):
        if IS_WIN and self.hwnd:
            # GetWindowRect gives physical pixels (Tk coords can be DPI-scaled)
            rect = window_rect(self.hwnd)
        else:
            rect = (self.root.winfo_rootx(), self.root.winfo_rooty(),
                    self.root.winfo_width(), self.root.winfo_height())
        if rect is None:
            return None
        x, y, w, h = rect
        sx, sy, sw, sh = screen_bounds()
        x, y = max(x, sx), max(y, sy)
        w = min(w, sx + sw - x)
        h = min(h, sy + sh - y)
        if w < 40 or h < 40:
            return None
        return x, y, w, h

    def _grab(self):
        rect = self._window_rect()
        if rect is None:
            return None
        if self.capture_mode == 'screen' and IS_WIN and self.hwnd:
            x, y, w, h = rect
            _user32.ShowWindow(self.hwnd, SW_HIDE)    # never capture itself
            time.sleep(0.08)                          # let DWM repaint
            try:
                return self._grabber.grab(x, y, w, h)
            finally:
                _user32.ShowWindow(self.hwnd, SW_SHOWNA)
        return self._grabber.capture(rect)

    def _tick(self):
        try:
            if not self.frozen and not self.busy \
                    and self.root.state() != 'iconic':
                img = self._grab()
                if img is not None:
                    self.source.push(img)
                    self._draw()
                    now = time.perf_counter()
                    inst = 1.0 / max(1e-6, now - self._t_prev)
                    self._fps_meas = self._fps_meas * 0.9 + inst * 0.1
                    self._t_prev = now
                    self._set_status()
        finally:
            self.root.after(15, self._tick)

    # ------------------------------------------------------------ render

    def _draw(self):
        src = self.source
        cw_px = max(160, self.canvas.winfo_width())
        ch_px = max(120, self.canvas.winfo_height())
        text, colors = src.frame()
        rows = text.count('\n') + 1
        if rows < 1:
            return
        ch = max(10, min(80, min(ch_px // rows, 2 * cw_px // max(1, src.width))))
        cw = max(5, ch // 2)
        img = self.renderer.render(text, colors, src.char_set_name,
                                   src.halfblocks, src.color_height, cw, ch)
        scale = min(cw_px / img.shape[1], ch_px / img.shape[0], 4.0)
        size = (max(1, int(img.shape[1] * scale)),
                max(1, int(img.shape[0] * scale)))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        self._canvas_img(cv2.resize(img, size, interpolation=interp))

    # ------------------------------------------------------------ status

    def _set_status(self):
        state = "FROZEN" if self.frozen else "live %.0f fps" % self._fps_meas
        self.status.config(text=f"[{state}] {self.source.status_line()} | "
                                f"{HELP}")

    # ------------------------------------------------------------ keys

    def _k_freeze(self, _e=None):
        self.frozen = not self.frozen
        self._set_status()

    def _k_mode(self, event):
        key = event.char.lower()
        {'c': self.source.toggle_color, 'n': self.source.cycle_charset,
         'd': self.source.cycle_dither, 't': self.source.toggle_halfblocks,
         's': self.source.toggle_smooth}[key]()
        self._redraw()

    def _k_res(self, delta):
        self.source.resize(delta)
        self._redraw()

    def _redraw(self):
        if not self.frozen:
            img = self._grab()
            if img is not None:
                self.source.push(img)
        self._draw()
        self._set_status()

    def _k_topmost(self, _e=None):
        top = not self.root.attributes('-topmost')
        self.root.attributes('-topmost', top)
        self.post_status("Always-on-top: %s" % ("on" if top else "off"))

    def _k_save(self, event):
        if self.busy:
            return
        key = event.char.lower()
        self.busy = True

        def run():
            try:
                self.helper._export_key(key)
            except Exception as e:
                self.post_status(f"Export failed: {e}")
            self.root.after(0, lambda: setattr(self, 'busy', False))
        threading.Thread(target=run, daemon=True).start()

    def _k_help(self, _e=None):
        self._set_status()

    def quit(self, _e=None):
        try:
            self.root.destroy()
        except Exception:
            pass

    # ------------------------------------------------------------ menu

    def _make_menu(self):
        import tkinter as tk
        menubar = tk.Menu(self.root)
        opt = tk.Menu(menubar, tearoff=0)
        opt.add_command(label="Freeze (SPACE)", command=self._k_freeze)
        opt.add_command(label="Color (C)", command=self.source.toggle_color)
        opt.add_command(label="Charset (N)", command=self.source.cycle_charset)
        opt.add_command(label="Dither (D)", command=self.source.cycle_dither)
        opt.add_command(label="Half-blocks (T)",
                        command=self.source.toggle_halfblocks)
        opt.add_command(label="Smooth (S)", command=self.source.toggle_smooth)
        menubar.add_cascade(label="Options", menu=opt)
        self.root.config(menu=menubar)


def parse_args(argv=None):
    p = ascii_common.FullHelpArgumentParser(
        description='Mirror the desktop under the window as live ASCII')
    ascii_common.add_ascii_mode_args(
        p, default_width=140,
        width_help='internal ASCII width in chars, +/- adjusts it (140)')
    p.add_argument('--capture', choices=['windows', 'screen'], default='windows',
                   help='windows: flicker-free PrintWindow composition '
                        '(default); screen: classic screenshot capture that '
                        'hides the window briefly per grab')
    p.add_argument('--no-topmost', action='store_false', dest='topmost')
    p.set_defaults(topmost=True)
    return p.parse_args(argv)


def main(argv=None):
    ascii_common.setup_console()
    args = parse_args(argv)
    import tkinter as tk
    root = tk.Tk()
    app = DesktopApp(root, vars(args))
    sys.stdout = GuiStatusWriter(app.post_status)
    sys.stderr = GuiStatusWriter(app.post_status)
    root.mainloop()


if __name__ == '__main__':
    main()
