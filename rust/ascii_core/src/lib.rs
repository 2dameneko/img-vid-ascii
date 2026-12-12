//! ascii_core: Rust hot paths for img-vid-ascii.
//!
//! Functions replacing the Python/numba inner loops of the ASCII <-> video
//! pipeline, running fully parallel (rayon) and without the GIL:
//!   * `prepare_char_indices` — map frame texts to a (batch, h, w) int32 index array;
//!   * `render_atlas`         — blit glyph tiles from a font atlas into RGB frames;
//!   * `gray_to_ascii`        — map a grayscale buffer to ASCII text via a LUT;
//!   * `fs_dither`            — Floyd–Steinberg error diffusion.

use std::collections::HashMap;

use ndarray::{Array2, Array3, Array4};
use numpy::{PyArray2, PyArray3, PyArray4, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

fn to_pyerr<E: std::fmt::Display>(e: E) -> PyErr {
    PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string())
}

/// Map ASCII frame texts to glyph indices (-1 = unknown/blank).
///
/// `mapping` maps character -> atlas index (int).
#[pyfunction]
#[pyo3(signature = (frames, width, height, mapping))]
fn prepare_char_indices<'py>(
    py: Python<'py>,
    frames: Vec<String>,
    width: usize,
    height: usize,
    mapping: &Bound<'py, PyDict>,
) -> PyResult<Py<PyArray3<i32>>> {
    let mut map: HashMap<char, i32> = HashMap::new();
    for (k, v) in mapping.iter() {
        if let (Ok(c), Ok(i)) = (k.extract::<char>(), v.extract::<i32>()) {
            map.insert(c, i);
        }
    }
    let n = frames.len();
    let blank = map.get(&' ').copied().unwrap_or(-1);
    let rows: Vec<Vec<i32>> = frames
        .into_par_iter()
        .map(|text| {
            let text = text.strip_prefix('\n').unwrap_or(&text);
            let text = text.strip_suffix('\n').unwrap_or(text);
            let mut out = vec![-1i32; width * height];
            for (y, line) in text.split('\n').take(height).enumerate() {
                let row = &mut out[y * width..(y + 1) * width];
                let mut x = 0;
                for c in line.chars().take(width) {
                    row[x] = map.get(&c).copied().unwrap_or(-1);
                    x += 1;
                }
                // short lines are space-padded, like the Python implementation
                for cell in &mut row[x..width] {
                    *cell = blank;
                }
            }
            out
        })
        .collect();
    let flat: Vec<i32> = rows.into_iter().flatten().collect();
    let arr = Array3::from_shape_vec((n, height, width), flat).map_err(to_pyerr)?;
    Ok(PyArray3::from_owned_array(py, arr).to_owned().unbind())
}

/// Blit glyph tiles for a batch of index arrays into an RGB image batch.
///
/// `indices`: (B, h, w) int32; `atlas`: (N, char_h, char_w, 3) uint8 (C-contiguous).
/// Returns (B, h*char_h, w*char_w, 3) uint8.
#[pyfunction]
fn render_atlas<'py>(
    py: Python<'py>,
    indices: PyReadonlyArray3<'py, i32>,
    atlas: PyReadonlyArray4<'py, u8>,
) -> PyResult<Py<PyArray4<u8>>> {
    let idx = indices.as_array();
    let at = atlas.as_array();
    let [n, h, w] = <[usize; 3]>::try_from(idx.shape()).map_err(to_pyerr)?;
    let [tiles, ch, cw, bpp] = <[usize; 4]>::try_from(at.shape()).map_err(to_pyerr)?;
    let img_h = h * ch;
    let img_w = w * cw;
    let frame_len = img_h * img_w * bpp;
    let tile_bytes = ch * cw * bpp;

    // flat C-order views (both inputs come from numpy C-contiguous arrays)
    let idx = idx.as_standard_layout().as_slice().ok_or_else(|| to_pyerr("indices not contiguous"))?.to_vec();
    let atlas = at.as_standard_layout().as_slice().ok_or_else(|| to_pyerr("atlas not contiguous"))?.to_vec();

    let frames: Vec<u8> = (0..n)
        .into_par_iter()
        .flat_map(|b| {
            let mut img = vec![0u8; frame_len];
            let idx_base = b * h * w;
            for y in 0..h {
                let row_y = y * ch;
                for x in 0..w {
                    let ci = idx[idx_base + y * w + x];
                    if ci < 0 || (ci as usize) >= tiles {
                        continue;
                    }
                    let tile_base = ci as usize * tile_bytes;
                    let x0 = x * cw * bpp;
                    let row_bytes = cw * bpp;
                    for dy in 0..ch {
                        let dst = (row_y + dy) * img_w * bpp + x0;
                        let src = tile_base + dy * row_bytes;
                        img[dst..dst + row_bytes].copy_from_slice(&atlas[src..src + row_bytes]);
                    }
                }
            }
            img
        })
        .collect();

    let arr = Array4::from_shape_vec((n, img_h, img_w, bpp), frames).map_err(to_pyerr)?;
    Ok(PyArray4::from_owned_array(py, arr).to_owned().unbind())
}

/// Map a grayscale (h, w) uint8 buffer to an ASCII string using `lut` characters.
/// Output: rows joined by '\n'.
#[pyfunction]
fn gray_to_ascii<'py>(
    gray: PyReadonlyArray2<'py, u8>,
    lut: &str,
) -> PyResult<String> {
    let g = gray.as_array();
    let levels: Vec<char> = lut.chars().collect();
    let n = levels.len().max(2) as f32;
    let scale = 255.0f32 / (n - 1.0);
    let [h, w] = <[usize; 2]>::try_from(g.shape()).map_err(to_pyerr)?;
    let rows: Vec<String> = (0..h)
        .into_par_iter()
        .map(|y| {
            let mut s = String::with_capacity(w * 4);
            for x in 0..w {
                let mut i = (g[[y, x]] as f32 / scale) as usize;
                if i >= levels.len() {
                    i = levels.len() - 1;
                }
                s.push(levels[i]);
            }
            s
        })
        .collect();
    Ok(rows.join("\n"))
}

/// Floyd–Steinberg dithering of a grayscale image onto `levels` quantization
/// steps. Error diffusion is inherently sequential (top-left to bottom-right),
/// so this runs single-threaded but natively — orders of magnitude faster
/// than the Python loop. Returns the dithered+quantized image as float32
/// (same semantics as the Python fallback).
#[pyfunction]
fn fs_dither<'py>(
    py: Python<'py>,
    gray: PyReadonlyArray2<'py, u8>,
    levels: usize,
) -> PyResult<Py<PyArray2<f32>>> {
    let g = gray.as_array();
    let [h, w] = <[usize; 2]>::try_from(g.shape()).map_err(to_pyerr)?;
    let levels = levels.max(2) as f32;
    let step = 255.0f32 / (levels - 1.0);
    let mut buf: Vec<f32> = g.iter().map(|v| *v as f32).collect();
    let mut out: Vec<f32> = vec![0.0; h * w];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let old = buf[i];
            let q = ((old / step).round() * step).clamp(0.0, 255.0);
            out[i] = q;
            let err = old - q;
            if x + 1 < w {
                buf[i + 1] += err * 7.0 / 16.0;
            }
            if y + 1 < h {
                if x > 0 {
                    buf[i + w - 1] += err * 3.0 / 16.0;
                }
                buf[i + w] += err * 5.0 / 16.0;
                if x + 1 < w {
                    buf[i + w + 1] += err * 1.0 / 16.0;
                }
            }
        }
    }
    let arr = Array2::from_shape_vec((h, w), out).map_err(to_pyerr)?;
    Ok(PyArray2::from_owned_array(py, arr).to_owned().unbind())
}

#[pymodule]
fn ascii_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(prepare_char_indices, m)?)?;
    m.add_function(wrap_pyfunction!(render_atlas, m)?)?;
    m.add_function(wrap_pyfunction!(gray_to_ascii, m)?)?;
    m.add_function(wrap_pyfunction!(fs_dither, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
