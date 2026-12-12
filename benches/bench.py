"""Benchmarks for img-vid-ascii.

Measures the three hot workflows:
  convert  : video/image -> .ascii  (ascii_converter)
  record   : .ascii -> mp4/png      (ascii_recorder)
  frame    : micro-benchmark of single frame -> ASCII string processing
  parse    : .ascii file loading/parsing (player/recorder share this path)

Usage:
  python benches/bench.py [--tag baseline] [--quick]

Results are written to benches/results_<tag>.json and printed as a table.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src')
BENCHES = os.path.join(ROOT, 'benches')
sys.path.insert(0, SRC)


def bench_convert_video(clip, width=120, charset='standard'):
    """Full video -> .ascii conversion (in-process)."""
    import ascii_converter
    out = tempfile.mktemp(suffix='.ascii')
    t0 = time.perf_counter()
    ascii_converter.video_to_ascii(clip, output_path=out, ascii_width=width,
                                   char_set_name=charset, extract_audio_flag=False)
    dt = time.perf_counter() - t0
    size = os.path.getsize(out)
    # frames from metadata
    import zipfile
    with zipfile.ZipFile(out) as z:
        meta = json.loads(z.read('video.ascii').split(b'\n', 1)[0])
    os.remove(out)
    return {'seconds': dt, 'frames': meta['total_frames'],
            'fps_rate': meta['total_frames'] / dt, 'out_bytes': size}


def bench_convert_image(img, charset='standard'):
    """Image -> .ascii conversion (in-process)."""
    import ascii_converter
    out = tempfile.mktemp(suffix='.ascii')
    t0 = time.perf_counter()
    ascii_converter.video_to_ascii(img, output_path=out, ascii_width=200,
                                   char_set_name=charset, extract_audio_flag=False)
    dt = time.perf_counter() - t0
    size = os.path.getsize(out)
    os.remove(out)
    return {'seconds': dt, 'out_bytes': size}


def bench_record(ascii_path, width=None, max_frames=None):
    """.ascii -> mp4 recording (subprocess: full pipeline incl. numba + ffmpeg)."""
    script = r'''
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
from ascii_recorder import ASCIIVideoRecorder, setup_ffmpeg
inp, out = sys.argv[2], sys.argv[3]
t0 = time.perf_counter()
r = ASCIIVideoRecorder(inp, out)
ok = r.record()
dt = time.perf_counter() - t0
print("RESULT" + json.dumps({"seconds": dt, "ok": bool(ok), "frames": getattr(r, "total_frames", 0),
                             "out_bytes": os.path.getsize(out) if os.path.exists(out) else 0}))
'''
    out = tempfile.mktemp(suffix='.mp4')
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, '-c', script, SRC, ascii_path, out],
                       capture_output=True, text=True)
    dt_wall = time.perf_counter() - t0
    res = None
    for line in p.stdout.splitlines():
        if line.startswith('RESULT'):
            res = json.loads(line[6:])
    if os.path.exists(out):
        os.remove(out)
    if res is None:
        return {'seconds': dt_wall, 'ok': False, 'stderr': p.stderr[-800:]}
    res['wall_seconds'] = dt_wall
    res['fps_rate'] = res.get('frames', 0) / res['seconds'] if res['seconds'] else 0
    return res


def bench_frame_processing(clip, width=120, n_frames=100):
    """Micro-benchmark: raw frame -> ascii string (no I/O)."""
    import cv2
    import ascii_converter
    cs = ascii_converter.get_char_set('standard')
    cap = cv2.VideoCapture(clip)
    frames = []
    while len(frames) < n_frames:
        ret, fr = cap.read()
        if not ret:
            break
        frames.append(fr)
    cap.release()
    h_ratio = frames[0].shape[0] / frames[0].shape[1] / 2
    t0 = time.perf_counter()
    for fr in frames:
        ascii_converter.process_frame_direct(fr, width, h_ratio, cs)
    dt = time.perf_counter() - t0
    return {'frames': len(frames), 'seconds': dt,
            'fps_rate': len(frames) / dt, 'width': width}


def bench_parse(ascii_path):
    """.ascii zip read + frame split (player/recorder startup cost)."""
    import zipfile
    t0 = time.perf_counter()
    with zipfile.ZipFile(ascii_path) as z:
        data = z.read('video.ascii').decode('utf-8')
    t1 = time.perf_counter()
    lines = data.split('\n', 1)
    meta = json.loads(lines[0])
    fw = meta['width']
    frames = [f for f in lines[1].split('=' * fw) if f != '']
    dt = time.perf_counter() - t0
    return {'seconds': dt, 'decompress': t1 - t0, 'frames': len(frames),
            'raw_bytes': len(data)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='baseline')
    ap.add_argument('--quick', action='store_true', help='smaller workloads')
    args = ap.parse_args()

    clip = os.path.join(BENCHES, 'clip_8s.mp4')
    if not os.path.exists(clip):
        sys.exit(f'benchmark clip missing: {clip}')
    img = os.path.join(ROOT, 'samples', 'images', 'star.jpg')
    sample_ascii = os.path.join(ROOT, 'samples', 'video', 'Bad_Apple_PV_demo.ascii')
    if args.quick:
        sample_ascii = os.path.join(ROOT, 'samples', 'images', 'star_standard_mono.ascii')

    results = {'tag': args.tag, 'python': sys.version, 'platform': sys.platform,
               'bench': {}}

    print('== convert video (8s clip, w=120) ==', flush=True)
    results['bench']['convert_video'] = bench_convert_video(clip)
    print(json.dumps(results['bench']['convert_video']), flush=True)

    print('== convert image (star.jpg, w=200) ==', flush=True)
    results['bench']['convert_image'] = bench_convert_image(img)
    print(json.dumps(results['bench']['convert_image']), flush=True)

    print('== frame processing micro (w=120) ==', flush=True)
    results['bench']['frame_processing'] = bench_frame_processing(clip)
    print(json.dumps(results['bench']['frame_processing']), flush=True)

    print('== parse .ascii (Bad_Apple_PV_demo) ==', flush=True)
    results['bench']['parse_ascii'] = bench_parse(sample_ascii)
    print(json.dumps(results['bench']['parse_ascii']), flush=True)

    print('== record .ascii -> mp4 (Bad_Apple_PV_demo) ==', flush=True)
    results['bench']['record_ascii'] = bench_record(sample_ascii)
    print(json.dumps(results['bench']['record_ascii']), flush=True)

    out_path = os.path.join(BENCHES, f'results_{args.tag}.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved to {out_path}')


if __name__ == '__main__':
    main()
