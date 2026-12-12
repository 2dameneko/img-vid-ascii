"""Reconstruct images/videos (PNG/MP4) from .ascii files (see ascii_common)."""
import argparse
import json
import multiprocessing as mp
from contextlib import nullcontext
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np
from numba import jit, prange
from PIL import Image, ImageDraw, ImageFont

import ascii_common
from charsets import CHAR_SETS

FFMPEG_PATH = 'ffmpeg'

# Optional Rust acceleration (rayon, no GIL). Falls back to numba/CPU + process pool.
HAVE_RUST = False
if not os.environ.get('ASCII_CORE_DISABLE'):
    try:
        import ascii_core
        HAVE_RUST = True
    except ImportError:
        pass


def setup_ffmpeg():
    global FFMPEG_PATH
    FFMPEG_PATH, _, _ = ascii_common.setup_ffmpeg()


@jit(nopython=True, fastmath=True, parallel=True)
def render_chars_batch_numba(char_indices, font_array_flat, char_height, char_width,
                             height_chars, width_chars):
    batch_size = char_indices.shape[0]
    img_height = height_chars * char_height
    img_width = width_chars * char_width
    img = np.zeros((batch_size, img_height, img_width, 3), dtype=np.uint8)
    for b in prange(batch_size):
        for y in range(height_chars):
            for x in range(width_chars):
                char_idx = char_indices[b, y, x]
                if char_idx >= 0:
                    y_start = y * char_height
                    y_end = y_start + char_height
                    x_start = x * char_width
                    x_end = x_start + char_width
                    char_start = char_idx * char_height * char_width * 3
                    char_end = char_start + char_height * char_width * 3
                    char_data = font_array_flat[char_start:char_end].reshape(char_height, char_width, 3)
                    img[b, y_start:y_end, x_start:x_end] = char_data
    return img


def is_runic_char(char):
    code_point = ord(char)
    return 0x16A0 <= code_point <= 0x16FF


def prepare_frame_batch_standalone(batch_frames, width_chars, height_chars, char_to_idx):
    """Map ASCII frame texts to an int32 array of glyph indices (-1 = blank)."""
    batch_size = len(batch_frames)
    char_indices = np.full((batch_size, height_chars, width_chars), -1, dtype=np.int32)
    for i, frame_text in enumerate(batch_frames):
        # a frame text coming straight from between '=' separators may carry
        # leading/trailing newlines; drop at most one of each so rows align
        if frame_text.startswith('\n'):
            frame_text = frame_text[1:]
        if frame_text.endswith('\n'):
            frame_text = frame_text[:-1]
        lines = frame_text.split('\n')[:height_chars]
        for y, line in enumerate(lines):
            if len(line) < width_chars:
                line = line.ljust(width_chars)
            elif len(line) > width_chars:
                line = line[:width_chars]
            row = char_indices[i, y]
            for x, char in enumerate(line):
                idx = char_to_idx.get(char, -1)
                if idx != -1:
                    row[x] = idx
    return char_indices


def can_render_rune(font, rune='ᚠ'):
    """Check if the font can render the rune (Fehu) with a non-empty glyph."""
    try:
        bbox = font.getbbox(rune)
        return bbox[2] - bbox[0] > 0 and bbox[3] - bbox[1] > 0
    except Exception:
        return False


class ASCIIVideoRecorder:
    VIDEO_EXTS = ('.mp4', '.avi', '.mkv', '.mov', '.gif', '.webp')

    def __init__(self, input_path, output_path, force_luminance=False, encoder='auto'):
        self.input_path = input_path
        self.output_path = output_path
        self.force_luminance = force_luminance
        self.color_mode = False
        self.halfblocks = False
        self.color_height = 0
        self._palette = None
        self.temp_dir = ascii_common.make_temp_dir()
        self.audio_file = None
        self.fps = 30.0
        self.char_width_px = 10
        self.char_height_px = 20
        self.video_writer = None
        self.font_array = None
        self.char_to_idx = None
        self.font_array_flat = None
        self.max_width = 1920
        self.max_height = 1080
        self.output_width = 0
        self.output_height = 0
        self.scale_factor = 1.0
        self.frame_timestamps = []
        self.is_variable_fps = False
        self.char_set = None
        self.is_demo_mode = False
        self.cpu_count = min(mp.cpu_count(), 12)
        self.frame_width = 0
        self.frame_height = 0
        self.total_frames = 0
        self.gpu_encoder = self.detect_gpu_encoder(encoder)

    # hardware encoders; speed is decided by a real benchmark, not by name order
    HW_ENCODERS = [
        ('h264_nvenc', 'NVIDIA NVENC'),
        ('h264_qsv', 'Intel Quick Sync'),
        ('h264_amf', 'AMD AMF'),
        ('h264_videotoolbox', 'Apple VideoToolbox'),
    ]
    ENCODER_ALIASES = {'nvenc': 'h264_nvenc', 'qsv': 'h264_qsv',
                       'amf': 'h264_amf', 'videotoolbox': 'h264_videotoolbox',
                       'x264': None, 'auto': 'auto', 'recheck': 'recheck'}
    # hardware wins if not clearly slower than CPU (offloading encoding
    # leaves the CPU free for ASCII rendering, which is the real bottleneck)
    HW_TOLERANCE = 1.3
    _bench_cache = {}

    @staticmethod
    def _bench_cache_file():
        # inside the installation folder, like everything else
        cache_dir = os.path.join(ascii_common.ROOT_DIR, '.cache')
        os.makedirs(cache_dir, exist_ok=True)
        return os.path.join(cache_dir, 'encoder_bench.json')

    @staticmethod
    def _bench_key():
        """ffmpeg binary + version + platform: the machine identity that the
        benchmark result is valid for."""
        try:
            out = subprocess.run([FFMPEG_PATH, '-version'], capture_output=True,
                                 timeout=10).stdout
            version = out.decode(errors='replace').split('\n', 1)[0].strip()
        except Exception:
            version = 'unknown'
        return f'{FFMPEG_PATH}|{version}|{sys.platform}'

    def detect_gpu_encoder(self, mode='auto'):
        force_recheck = mode == 'recheck'
        if force_recheck:
            mode = 'auto'
        if mode in self.ENCODER_ALIASES and mode != 'auto':
            encoder = self.ENCODER_ALIASES[mode]
            if encoder is None:
                print("Encoder: CPU (libx264) as requested")
                return None
            if self._encoder_works(encoder):
                print(f"Encoder: {mode} ({encoder}) as requested")
                return encoder
            print(f"Warning: encoder {encoder} unavailable on this machine, "
                  f"falling back to auto-detection")
            mode = 'auto'
        try:
            subprocess.run([FFMPEG_PATH, '-version'], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            print("FFmpeg not found, using CPU encoding")
            return None
        if FFMPEG_PATH in ASCIIVideoRecorder._bench_cache:
            return ASCIIVideoRecorder._bench_cache[FFMPEG_PATH]
        key = self._bench_key()
        cache_file = self._bench_cache_file()
        if not force_recheck:
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    disk = json.load(f)
                if key in disk:
                    chosen = disk[key]
                    ASCIIVideoRecorder._bench_cache[FFMPEG_PATH] = chosen
                    print(f"Encoder: {chosen or 'libx264 (CPU)'} "
                          f"(cached benchmark, re-check with --encoder recheck)")
                    return chosen
            except (OSError, ValueError):
                pass
        results = {}
        for encoder, name in self.HW_ENCODERS:
            fps = self._bench_encoder(encoder)
            if fps is not None:
                results[encoder] = (fps, name)
        cpu_fps = self._bench_encoder(None)
        print("Encoder benchmark (1920x1080 test clip):")
        for encoder, name in self.HW_ENCODERS:
            if encoder in results:
                print(f"  {name:22s} {results[encoder][0]:7.0f} fps")
            else:
                print(f"  {name:22s} unavailable")
        print(f"  {'CPU libx264':22s} {cpu_fps:7.0f} fps"
              if cpu_fps else "  CPU libx264            failed")
        # hardware is handicapped by HW_TOLERANCE: it wins unless x264 is
        # clearly faster (and x264 also steals CPU from ASCII rendering)
        best_hw = max(results, key=lambda e: results[e][0]) if results else None
        chosen = best_hw
        if best_hw and cpu_fps and cpu_fps > results[best_hw][0] * self.HW_TOLERANCE:
            chosen = None
        if chosen:
            print(f"Selected GPU encoder: {results[chosen][1]} ({chosen})")
        else:
            print("Selected CPU encoding (libx264)")
        ASCIIVideoRecorder._bench_cache[FFMPEG_PATH] = chosen
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump({key: chosen}, f)
        except OSError:
            pass
        return chosen

    def _encoder_works(self, encoder):
        cmd = [FFMPEG_PATH, '-hide_banner', '-loglevel', 'error',
               '-f', 'lavfi', '-i', 'nullsrc', '-c:v', encoder,
               '-frames:v', '1', '-f', 'null', '-']
        try:
            return subprocess.run(cmd, capture_output=True, timeout=15).returncode == 0
        except Exception:
            return False

    def _bench_encoder(self, encoder, seconds=6.0):
        """Encode a synthetic 1080p clip with real settings; return fps
        (or None when the encoder is unusable). Long enough that GPU session
        init (~1-2s, paid once in the real pipeline too) doesn't dominate."""
        settings = self._encoder_settings(encoder)
        cmd = ([FFMPEG_PATH, '-hide_banner', '-loglevel', 'error', '-f', 'lavfi',
                '-i', f'testsrc=size=1920x1080:rate=30:duration={seconds}',
                '-pix_fmt', 'yuv420p']
               + settings + ['-f', 'null', '-'])
        try:
            t0 = time.perf_counter()
            rc = subprocess.run(cmd, capture_output=True, timeout=120).returncode
            dt = time.perf_counter() - t0
            if rc != 0 or dt <= 0:
                return None
            return (seconds * 30) / dt
        except Exception:
            return None

    def _encoder_settings(self, encoder):
        if encoder:
            if 'nvenc' in encoder:
                return ['-c:v', encoder, '-preset', 'p7', '-qp', '35',
                        '-profile:v', 'main']
            if 'amf' in encoder:
                return ['-c:v', encoder, '-quality', 'quality',
                        '-qp_i', '31', '-qp_p', '33', '-qp_b', '35', '-profile:v', 'main']
            if 'qsv' in encoder:
                return ['-c:v', encoder, '-preset', 'veryslow',
                        '-global_quality', '35', '-profile:v', 'main']
            if 'videotoolbox' in encoder:
                return ['-c:v', encoder, '-profile:v', 'main', '-q:v', '75']
        # explicit yuv420p: bgr24 input otherwise negotiates to yuv444p,
        # which the main profile rejects and the encoder fails to open
        return ['-c:v', 'libx264', '-crf', '35', '-profile:v', 'main',
                '-pix_fmt', 'yuv420p', '-tune', 'animation', '-preset', 'slow']

    def get_ffmpeg_quality_settings(self):
        out_ext = os.path.splitext(self.output_path)[1].lower()
        if out_ext == '.gif':
            return ['-c:v', 'gif']
        if out_ext == '.webp':
            return ['-c:v', 'libwebp', '-lossless', '0', '-q:v', '75']
        return self._encoder_settings(self.gpu_encoder)

    def extract_files(self):
        return ascii_common.extract_container(self.input_path, self.temp_dir)

    def create_font_array(self):
        if not self.char_set:
            print("Error: Character set not loaded")
            return False
        unique_chars = set(self.char_set)
        print(f"Creating font array for {len(unique_chars)} unique characters")
        script_dir = os.path.dirname(os.path.abspath(__file__))
        font_cascadia = None
        font_runic = None
        try:
            font_cascadia = ImageFont.truetype(os.path.join(script_dir, "CascadiaCode.ttf"),
                                               int(self.char_height_px * 0.8))
        except OSError:
            font_cascadia = ImageFont.load_default()
        try:
            font_runic = ImageFont.truetype(os.path.join(script_dir, "BabelStoneRunic.ttf"),
                                            int(self.char_height_px * 0.8))
        except OSError:
            font_runic = font_cascadia

        if any(is_runic_char(char) for char in unique_chars):
            supports_runes = can_render_rune(font_runic)
            print(f"Can use rune: {supports_runes}")

        char_images = np.zeros((len(unique_chars), self.char_height_px,
                                self.char_width_px, 3), dtype=np.uint8)
        char_mapping = {}
        for idx, char in enumerate(unique_chars):
            char_mapping[char] = idx
            if char == ' ':
                continue  # stays black (blank tile)
            font_to_use = font_runic if is_runic_char(char) else font_cascadia
            img_bgr = np.zeros((self.char_height_px, self.char_width_px, 3), dtype=np.uint8)
            pil_image = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_image)
            try:
                bbox = font_to_use.getbbox(char)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]
                x_offset = max(0, (self.char_width_px - text_width) // 2)
                y_offset = max(0, (self.char_height_px - text_height) // 2)
                draw.text((x_offset, y_offset), char, font=font_to_use, fill=(255, 255, 255))
                char_images[idx] = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            except Exception as e:
                print(f"Warning: Could not render character '{repr(char)}': {e}")
                char_images[idx] = 255
        self.font_array = char_images
        self.char_to_idx = char_mapping
        self.font_array_flat = char_images.reshape(-1)
        return True

    def calculate_output_dimensions(self, width_chars, height_chars):
        raw_width = width_chars * self.char_width_px
        raw_height = height_chars * self.char_height_px
        width_ratio = self.max_width / raw_width
        height_ratio = self.max_height / raw_height
        self.scale_factor = min(width_ratio, height_ratio, 1.0)
        self.output_width = int(raw_width * self.scale_factor)
        self.output_height = int(raw_height * self.scale_factor)
        self.output_width = (self.output_width // 2) * 2
        self.output_height = (self.output_height // 2) * 2
        return self.output_width, self.output_height

    def init_video_recording(self, width_chars, height_chars):
        video_width, video_height = self.calculate_output_dimensions(width_chars, height_chars)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(
            os.path.join(self.temp_dir, "temp_recording.mp4"),
            fourcc, self.fps, (video_width, video_height)
        )
        if not self.video_writer.isOpened():
            print("Error: Failed to initialize video writer")
            return False
        fps_display = f"{self.fps:.2f}" if not self.is_variable_fps else "Variable"
        print(f"Recording initialized: {video_width}x{video_height} @ {fps_display} FPS")
        return True

    def render_frame_batch_optimized(self, char_indices):
        if len(char_indices) == 0:
            return np.array([])
        try:
            return render_chars_batch_numba(
                char_indices, self.font_array_flat,
                self.char_height_px, self.char_width_px,
                char_indices.shape[1], char_indices.shape[2])
        except Exception as e:
            print(f"Numba rendering failed, falling back to CPU: {e}")
            return self.render_frame_batch_cpu(char_indices)

    def render_frame_batch_cpu(self, char_indices):
        batch_size, height_chars, width_chars = char_indices.shape
        img_height = height_chars * self.char_height_px
        img_width = width_chars * self.char_width_px
        rendered_frames = np.zeros((batch_size, img_height, img_width, 3), dtype=np.uint8)
        for b in range(batch_size):
            for y in range(height_chars):
                y_start = y * self.char_height_px
                for x in range(width_chars):
                    char_idx = char_indices[b, y, x]
                    if char_idx >= 0:
                        x_start = x * self.char_width_px
                        rendered_frames[b, y_start:y_start + self.char_height_px,
                                        x_start:x_start + self.char_width_px] = \
                            self.font_array[char_idx]
        return rendered_frames

    def finalize_recording_vfr(self):
        temp_video = os.path.join(self.temp_dir, "temp_recording.mp4")
        if not os.path.exists(temp_video):
            print("Error: Temporary video file not found")
            return
        if self.audio_file:
            print("Creating variable frame rate video with audio...")
            try:
                temp_vfr_video = os.path.join(self.temp_dir, "vfr_video.mp4")
                cmd = [FFMPEG_PATH, '-y', '-i', temp_video,
                       '-vf', 'setpts=N/TB/30', '-vsync', '0'] \
                    + self.get_ffmpeg_quality_settings() + [temp_vfr_video]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
                cmd = [FFMPEG_PATH, '-y', '-i', temp_vfr_video, '-i', self.audio_file,
                       '-c:v', 'copy', '-c:a', 'copy',
                       '-map', '0:v:0', '-map', '1:a:0', '-shortest', self.output_path]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
                print(f"Variable frame rate video with audio saved to {self.output_path}")
            except Exception as e:
                print(f"Error creating VFR video with audio: {e}")
                self.finalize_recording_cfr()
        else:
            try:
                cmd = [FFMPEG_PATH, '-y', '-i', temp_video,
                       '-vf', 'setpts=N/TB/30', '-vsync', '0'] \
                    + self.get_ffmpeg_quality_settings() + [self.output_path]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
                print(f"Variable frame rate video saved to {self.output_path}")
            except Exception as e:
                print(f"Error creating VFR video: {e}")
                self.finalize_recording_cfr()

    def _encode_temp_video(self, extra_inputs=None, map_args=None):
        """Re-encode temp_recording.mp4 to output_path with quality settings."""
        temp_video = os.path.join(self.temp_dir, "temp_recording.mp4")
        cmd = [FFMPEG_PATH, '-y', '-i', temp_video]
        cmd += (extra_inputs or [])
        cmd += self.get_ffmpeg_quality_settings()
        cmd += (map_args or [])
        cmd.append(self.output_path)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def finalize_recording_cfr(self):
        temp_video = os.path.join(self.temp_dir, "temp_recording.mp4")
        if not os.path.exists(temp_video):
            print("Error: Temporary video file not found")
            return
        try:
            if self.audio_file:
                print("Muxing audio with video (high quality)...")
                self._encode_temp_video(
                    extra_inputs=['-i', self.audio_file],
                    map_args=['-c:a', 'copy', '-map', '0:v:0', '-map', '1:a:0', '-shortest'])
                print(f"High quality video with audio saved to {self.output_path}")
            else:
                self._encode_temp_video()
                print(f"High quality video saved to {self.output_path}")
        except Exception as e:
            print(f"Error encoding: {e}. Copying raw recording instead.")
            shutil.copy(temp_video, self.output_path)
            print(f"Video saved to {self.output_path}")

    def _single_frame_image_path(self):
        if self.output_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            return self.output_path
        if self.output_path.endswith('.ascii'):
            return self.output_path + ".png"
        return os.path.splitext(self.output_path)[0] + ".png"

    def finalize_recording(self):
        if self.video_writer:
            self.video_writer.release()
        if self.total_frames == 1:
            img_path = self._single_frame_image_path()
            try:
                cap = cv2.VideoCapture(os.path.join(self.temp_dir, "temp_recording.mp4"))
                ret, frame = cap.read()
                if ret:
                    ascii_common.imwrite_unicode(img_path, frame)
                    print(f"Image saved to {img_path}")
                cap.release()
            except Exception as e:
                print(f"Error saving image: {e}")
        elif self.is_variable_fps and len(self.frame_timestamps) > 0:
            self.finalize_recording_vfr()
        else:
            self.finalize_recording_cfr()

    def cleanup(self):
        if self.temp_dir and os.path.exists(self.temp_dir):
            ascii_common.remove_tree(self.temp_dir)

    def _collect_charset(self, metadata, frames):
        """Determine all characters that must be in the glyph atlas.

        Prefer the charset recorded in metadata; additionally scan a bounded
        number of frames to catch anything else (demo mode, stray characters).
        """
        all_chars = set()
        char_set_name = metadata.get('char_set')
        if metadata.get('demo_all'):
            for cs in CHAR_SETS.values():
                all_chars.update(cs['chars'])
        elif char_set_name in CHAR_SETS:
            all_chars.update(CHAR_SETS[char_set_name]['chars'])
        sample = frames[:min(len(frames), 64)]
        for frame in sample:
            all_chars.update(frame)
        all_chars.add(' ')
        return ''.join(sorted(all_chars, key=ord))

    # ------------------------------------------------------------ color

    def _palette_bgr(self):
        if self._palette is None:
            self._palette = ascii_common.palette_rgb_bgr()
        return self._palette

    def render_batch_color(self, char_indices, color_chunks):
        """Tint glyph tiles with per-cell colors (color files, glyph mode)."""
        tiles = self.render_batch(char_indices)
        pal = self._palette_bgr()
        H, W = tiles.shape[1], tiles.shape[2]
        outs = []
        for bi, cbytes in enumerate(color_chunks):
            cnp = np.frombuffer(cbytes, dtype=np.uint8).reshape(
                self.frame_height, self.frame_width)
            cell_rgb = pal[cnp]
            color_img = cv2.resize(cell_rgb, (W, H), interpolation=cv2.INTER_NEAREST)
            outs.append(cv2.multiply(tiles[bi], color_img, scale=1.0 / 255.0))
        return outs

    def render_batch_halfblocks(self, color_chunks):
        """Half-block color files: each cell = top/bottom colored rectangles."""
        pal = self._palette_bgr()
        W = self.frame_width * self.char_width_px
        H = self.frame_height * self.char_height_px
        outs = []
        for cbytes in color_chunks:
            cnp = np.frombuffer(cbytes, dtype=np.uint8).reshape(
                self.color_height, self.frame_width)
            grid = pal[cnp]  # (color_height, w, 3) BGR
            outs.append(cv2.resize(grid, (W, H), interpolation=cv2.INTER_NEAREST))
        return outs

    # ------------------------------------------------------------ output backends

    def _prepare_backend(self):
        """Pick the output backend: direct image (1 frame), ffmpeg rawvideo pipe
        (CFR video, single encoding pass) or OpenCV temp file (VFR)."""
        self._backend = None
        self._pipe = None
        if self.total_frames == 1:
            self._backend = 'image'
            self._image_result = None
            return True
        self.calculate_output_dimensions(self.frame_width, self.frame_height)
        out_ext = os.path.splitext(self.output_path)[1].lower()
        if out_ext in ('.gif', '.webp'):
            self.audio_file = None  # containers don't carry our audio
        elif out_ext not in self.VIDEO_EXTS:
            self.output_path += '.mp4'
        if not self.is_variable_fps and not self.is_demo_mode and FFMPEG_PATH \
                and os.path.splitext(self.output_path)[1].lower() in self.VIDEO_EXTS:
            try:
                cmd = [FFMPEG_PATH, '-y',
                       '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                       '-s', f'{self.output_width}x{self.output_height}',
                       '-framerate', repr(self.fps), '-i', 'pipe:0']
                extra_inputs = ['-i', self.audio_file] if self.audio_file else []
                cmd += extra_inputs
                if out_ext == '.gif':
                    # one-pass palette for good gif colors
                    cmd += ['-vf',
                            'fps=15,split[a][b];[a]palettegen=stats_mode=diff[p];'
                            '[b][p]paletteuse=dither=bayer:bayer_scale=5']
                    cmd += ['-r', '15']
                cmd += self.get_ffmpeg_quality_settings()
                if self.audio_file:
                    cmd += ['-c:a', 'copy', '-map', '0:v:0', '-map', '1:a:0', '-shortest']
                cmd.append(self.output_path)
                self._pipe = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                              stdout=subprocess.DEVNULL,
                                              stderr=subprocess.DEVNULL)
                self._backend = 'pipe'
                print(f"Encoding via ffmpeg pipe ({self.get_ffmpeg_quality_settings()[1]})")
                return True
            except OSError as e:
                print(f"Warning: cannot start ffmpeg pipe ({e}), using temp file")
        # fallback / VFR: OpenCV temp file, re-encoded on finalize
        if not self.init_video_recording(self.frame_width, self.frame_height):
            return False
        self._backend = 'cv2'
        return True

    def _write_frame(self, img):
        if self._backend == 'pipe':
            self._pipe.stdin.write(img.tobytes())
        elif self._backend == 'image':
            if self._image_result is None:
                self._image_result = img
        else:
            self.video_writer.write(img)

    def _finalize_backend(self, failed=False):
        if self._backend == 'pipe':
            try:
                self._pipe.stdin.close()
            except OSError:
                pass
            ret = self._pipe.wait()
            if failed or ret != 0:
                print("Warning: ffmpeg pipe encoding failed; re-encoding from temp is "
                      "unavailable, output may be incomplete.")
            elif self.audio_file:
                print(f"High quality video with audio saved to {self.output_path}")
            else:
                print(f"High quality video saved to {self.output_path}")
        elif self._backend == 'image':
            img_path = self._single_frame_image_path()
            if self._image_result is not None:
                ascii_common.imwrite_unicode(img_path, self._image_result)
                print(f"Image saved to {img_path}")
        else:
            self.finalize_recording()

    # ------------------------------------------------------------ main

    def _prepare_batch(self, sub_batch):
        """ASCII texts -> int32 glyph index batch (Rust preferred)."""
        if HAVE_RUST:
            return ascii_core.prepare_char_indices(
                sub_batch, self.frame_width, self.frame_height, self.char_to_idx)
        return prepare_frame_batch_standalone(
            sub_batch, self.frame_width, self.frame_height, self.char_to_idx)

    def render_batch(self, char_indices):
        """int32 indices -> RGB frames (Rust > numba > CPU)."""
        if HAVE_RUST:
            return ascii_core.render_atlas(char_indices, self.font_array)
        return self.render_frame_batch_optimized(char_indices)

    def record(self):
        ascii_file, self.audio_file = self.extract_files()
        if not ascii_file:
            print("Error: Could not extract video file")
            return False
        try:
            source = ascii_common.load_ascii_from_file(ascii_file)
        except (ValueError, OSError) as e:
            print(f"Error: {e}")
            self.cleanup()
            return False
        metadata = source.metadata
        self.fps = float(metadata.get('fps', 30.0))
        self.frame_width = source.width
        self.frame_height = source.height
        self.is_variable_fps = metadata.get('variable_fps', False)
        self.frame_timestamps = metadata.get('timestamps', [])
        self.is_demo_mode = metadata.get('demo_all', False)
        self.halfblocks = source.halfblocks
        self.color_height = source.color_height
        self.color_mode = source.has_color and not self.force_luminance

        # clean, line-aligned frames (v1 or delta-decoded v2) + optional colors
        frames, colors = source.all_frames()
        self.total_frames = len(frames)
        fps_display = f"{self.fps:.2f}" if not self.is_variable_fps else "Variable"
        print(f"Total Frames: {self.total_frames}, FPS: {fps_display}, "
              f"Resolution: {self.frame_width}x{self.frame_height}"
              + (f" [color{', half-blocks' if self.halfblocks else ''}]"
                 if self.color_mode else ''))
        print(f"Using charset: {metadata.get('char_set')}")
        print("Extracting character set from frames...")
        self.char_set = self._collect_charset(metadata, frames)
        print(f"Extracted {len(self.char_set)} unique characters")

        if not (self.color_mode and self.halfblocks):
            print("Initializing high-quality font rendering...")
            if not self.create_font_array():
                print("Error: Could not create font array")
                self.cleanup()
                return False

        if self.total_frames == 1:
            self.output_path = self._single_frame_image_path()
        elif not self.output_path.lower().endswith(self.VIDEO_EXTS):
            if self.output_path.endswith('.ascii'):
                self.output_path = self.output_path + ".mp4"
            else:
                self.output_path = os.path.splitext(self.output_path)[0] + ".mp4"

        if not self._prepare_backend():
            self.cleanup()
            return False
        render_kind = ('halfblocks' if self.color_mode and self.halfblocks else
                       'color' if self.color_mode else
                       f'glyph:{"rust" if HAVE_RUST else "numba"}')
        print(f"Recording started (high quality, {render_kind} renderer)...")
        start_time = time.time()
        batch_size = min(50, max(30, self.cpu_count * 10))
        process_batch_size = min(10, max(5, self.cpu_count)) if not HAVE_RUST else 4
        chunk_size = batch_size * process_batch_size

        failed = False
        pool_ctx = (nullcontext() if (HAVE_RUST or self.color_mode or self.halfblocks)
                    else ProcessPoolExecutor(max_workers=self.cpu_count))
        try:
            with pool_ctx as pool:
                map_fn = None
                if pool is not None:
                    prepare_func = partial(prepare_frame_batch_standalone,
                                           width_chars=self.frame_width,
                                           height_chars=self.frame_height,
                                           char_to_idx=self.char_to_idx)
                    map_fn = lambda sb: pool.map(prepare_func, sb)
                for i in range(0, self.total_frames, chunk_size):
                    large_batch = frames[i:i + chunk_size]
                    large_colors = colors[i:i + chunk_size] if colors is not None else None
                    sub_batches = [large_batch[j:j + batch_size]
                                   for j in range(0, len(large_batch), batch_size)]
                    sub_colors = ([large_colors[j:j + batch_size]
                                   for j in range(0, len(large_batch), batch_size)]
                                  if large_colors is not None else None)
                    if self.color_mode and self.halfblocks:
                        # pure color rectangles: no glyph atlas needed at all
                        for cbatch in sub_colors:
                            imgs = self.render_batch_halfblocks(cbatch)
                            for img in imgs:
                                if self.output_width > 0 and self.output_height > 0 and \
                                   (img.shape[1] != self.output_width
                                    or img.shape[0] != self.output_height):
                                    img = cv2.resize(img, (self.output_width,
                                                            self.output_height),
                                                     interpolation=cv2.INTER_AREA)
                                self._write_frame(img)
                    else:
                        batches_iter = map_fn(sub_batches) if map_fn else \
                            (self._prepare_batch(sb) for sb in sub_batches)
                        for bi, char_indices_batch in enumerate(batches_iter):
                            if self.color_mode:
                                imgs = self.render_batch_color(char_indices_batch,
                                                               sub_colors[bi])
                            else:
                                imgs = self.render_batch(char_indices_batch)
                            for img in imgs:
                                if self.output_width > 0 and self.output_height > 0 and \
                                   (img.shape[1] != self.output_width
                                    or img.shape[0] != self.output_height):
                                    img = cv2.resize(img, (self.output_width,
                                                            self.output_height),
                                                     interpolation=cv2.INTER_AREA)
                                self._write_frame(img)
                    current_frame = i + len(large_batch)
                    if current_frame % (chunk_size * 5) == 0 or current_frame == self.total_frames:
                        elapsed = time.time() - start_time
                        percent = current_frame / self.total_frames * 100
                        print(f"Recorded {current_frame}/{self.total_frames} frames "
                              f"({percent:.1f}%) - {elapsed:.1f}s elapsed")
        except (BrokenPipeError, OSError) as e:
            print(f"Error while writing output: {e}")
            failed = True
        self._finalize_backend(failed=failed)
        self.cleanup()
        return not failed


def main():
    ascii_common.setup_console()
    setup_ffmpeg()
    parser = ascii_common.FullHelpArgumentParser(
        description='Record ASCII image/video to PNG/MP4 (High Quality)')
    parser.add_argument('input_file', help='Path to the ASCII image/video file, '
                        'or a folder to process recursively (each .ascii inside)')
    parser.add_argument('output_file', nargs='?',
                        help='Output file path (default: derived from input name). '
                             'Extensions: .mp4 .mkv .avi .mov .gif .webp .png .jpg')
    parser.add_argument('--no-color', action='store_true', dest='force_luminance',
                        help='Ignore the color layer; render classic white-on-black')
    parser.add_argument('--encoder', default='auto',
                        choices=['auto', 'recheck', 'nvenc', 'qsv', 'amf',
                                 'videotoolbox', 'x264'],
                        help='Video codec for mp4/mkv/avi output: auto picks the '
                             'fastest encoder (NVENC/QSV/AMF/VideoToolbox vs '
                             'libx264) from a benchmark cached per machine; '
                             'recheck forces a fresh benchmark')
    parser.add_argument('--probe', action='store_true',
                        help='Print metadata of the .ascii file and exit')
    args = parser.parse_args()
    inputs = ascii_common.expand_inputs([args.input_file], ('.ascii',), strict=True)
    if not inputs:
        print(f"Error: no .ascii file found at '{args.input_file}'")
        sys.exit(1)
    if args.probe:
        for f in inputs:
            print(ascii_common.probe(f))
            print()
        return

    batch = len(inputs) > 1
    if batch and args.output_file and not os.path.isdir(args.output_file):
        print("Note: with a folder input, output_file is used as an output "
              "directory (or omit it to write next to each source)")
    out_dir = (args.output_file or '').strip() if batch else ''
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    failed = 0
    for i, input_file in enumerate(inputs, 1):
        if batch:
            print(f"\n=== [{i}/{len(inputs)}] {input_file} ===")
        if batch and out_dir:
            output = os.path.join(out_dir, os.path.splitext(
                os.path.basename(input_file))[0] + '.mp4')
        else:
            output = args.output_file or input_file
        recorder = ASCIIVideoRecorder(input_file, output,
                                      force_luminance=args.force_luminance,
                                      encoder=args.encoder)
        if not recorder.record():
            failed += 1
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
