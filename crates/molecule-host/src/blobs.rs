//! Content-addressed image blob store and vision-optimal image normalization.
//!
//! Images passed through `read_file` or MCP tools are normalized on the host:
//! - Small images already within `1568 px` on the long edge and `<= 512 KiB`
//!   are passed through untouched (preserving lossless screenshots and diagrams).
//! - Animated GIFs `<= 2 MiB` are passed through untouched.
//! - Larger images have EXIF orientation applied, are downscaled to fit within
//!   `1568 px` on the long edge, and are encoded as lossy WebP (`q82`, stepping
//!   down if needed to stay `<= 2 MiB` so base64 stays safely under vision API
//!   payload caps).
//!
//! Normalized bytes are written once under `<workspace>/.molecule/blobs/<sha256>`
//! via `cap-primitives` on the workspace's held directory descriptor (or kept in
//! a bounded in-memory map for read-only workspaces). Session state stores only
//! the compact `{ mime_type, sha256, bytes }` reference (`ImageRefBlock`), and
//! the host resolves references back to inline `ImageBlock`s right before
//! calling the model provider.

use std::collections::{HashMap, VecDeque};
use std::io::{Cursor, Read as _, Write as _};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use image::imageops::FilterType;
use image::{AnimationDecoder as _, ImageDecoder as _, ImageReader};
use sha2::{Digest as _, Sha256};

use crate::hooks::ImageRefBlock;
use crate::workspace::{Workspace, WorkspaceMode};

/// Relative directory inside a workspace where content-addressed blobs live.
pub const BLOB_DIR_REL: &str = ".molecule/blobs";

/// Maximum accepted raw input image size (20 MiB, matching `molecule::tools`).
pub const MAX_INPUT_BYTES: usize = 20 * 1024 * 1024;

/// Maximum decoded pixel allocation during normalization (decompression-bomb guard).
pub const MAX_DECODE_ALLOC_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum accepted pixel width or height for decoding.
pub const MAX_DECODE_DIMENSION_PX: u32 = 16_384;

/// Target long-edge cap for vision models (pixels).
pub const MAX_LONG_EDGE_PX: u32 = 1568;

/// Images already `<= MAX_LONG_EDGE_PX` AND `<= PASSTHROUGH_MAX_BYTES` stay untouched.
pub const PASSTHROUGH_MAX_BYTES: usize = 512 * 1024;

/// Maximum output size after normalization (2 MiB raw -> ~2.67 MiB base64).
pub const MAX_OUTPUT_BYTES: usize = 2 * 1024 * 1024;

/// Maximum total bytes kept in `MemoryBlobStore` (for read-only workspaces).
pub const MAX_MEMORY_BLOB_BYTES: usize = 64 * 1024 * 1024;

const WEBP_QUALITY_STEPS: &[f32] = &[82.0, 65.0, 50.0];
const FALLBACK_LONG_EDGE_PX: u32 = 1024;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Result of [`normalize_image`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormalizedImage {
    pub mime_type: String,
    pub bytes: Vec<u8>,
}

/// Bounded in-memory blob fallback used when a workspace is mounted `ReadOnly`.
#[derive(Debug, Default)]
pub struct MemoryBlobStore {
    entries: HashMap<String, Vec<u8>>,
    order: VecDeque<String>,
    total_bytes: usize,
}

impl MemoryBlobStore {
    pub fn insert(&mut self, sha256: String, bytes: Vec<u8>) {
        if self.entries.contains_key(&sha256) {
            return;
        }
        let len = bytes.len();
        if len > MAX_MEMORY_BLOB_BYTES {
            return;
        }
        while self.total_bytes + len > MAX_MEMORY_BLOB_BYTES {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.len());
            }
        }
        self.total_bytes += len;
        self.order.push_back(sha256.clone());
        self.entries.insert(sha256, bytes);
    }

    pub fn get(&self, sha256: &str) -> Option<Vec<u8>> {
        self.entries.get(sha256).cloned()
    }
}

/// Returns `true` iff `s` is a 64-character lowercase hexadecimal SHA-256 digest.
pub fn is_valid_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn decode_limits() -> image::Limits {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_DECODE_DIMENSION_PX);
    limits.max_image_height = Some(MAX_DECODE_DIMENSION_PX);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    limits
}

fn is_animated_gif(raw: &[u8]) -> bool {
    let Ok(decoder) = image::codecs::gif::GifDecoder::new(Cursor::new(raw)) else {
        return false;
    };
    let mut frames = decoder.into_frames();
    frames.next().is_some() && frames.next().is_some()
}

fn encode_webp(img: &image::DynamicImage, quality: f32) -> Vec<u8> {
    if img.color().has_alpha() {
        let rgba = img.to_rgba8();
        webp::Encoder::from_rgba(rgba.as_raw(), rgba.width(), rgba.height())
            .encode(quality)
            .to_vec()
    } else {
        let rgb = img.to_rgb8();
        webp::Encoder::from_rgb(rgb.as_raw(), rgb.width(), rgb.height())
            .encode(quality)
            .to_vec()
    }
}

fn encode_webp_within_budget(img: &image::DynamicImage) -> Vec<u8> {
    let mut best = Vec::new();
    for &quality in WEBP_QUALITY_STEPS {
        let encoded = encode_webp(img, quality);
        if encoded.len() <= MAX_OUTPUT_BYTES {
            return encoded;
        }
        best = encoded;
    }
    if img.width().max(img.height()) > FALLBACK_LONG_EDGE_PX {
        let smaller = img.resize(
            FALLBACK_LONG_EDGE_PX,
            FALLBACK_LONG_EDGE_PX,
            FilterType::Lanczos3,
        );
        for &quality in &[60.0f32, 40.0f32] {
            let encoded = encode_webp(&smaller, quality);
            if encoded.len() <= MAX_OUTPUT_BYTES {
                return encoded;
            }
            best = encoded;
        }
    }
    best
}

fn decode_oriented_image(raw: &[u8]) -> Result<image::DynamicImage, String> {
    let mut reader = ImageReader::new(Cursor::new(raw))
        .with_guessed_format()
        .map_err(|e| format!("failed to inspect image format: {e}"))?;
    reader.limits(decode_limits());
    let mut decoder = reader
        .into_decoder()
        .map_err(|e| format!("failed to decode image: {e}"))?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut img = image::DynamicImage::from_decoder(decoder)
        .map_err(|e| format!("failed to decode image pixels: {e}"))?;
    img.apply_orientation(orientation);
    Ok(img)
}

/// Normalizes an image for LLM vision consumption.
///
/// Pass-through rules:
/// - Images whose dimensions are `<= 1568 px` on the long edge AND whose size
///   is `<= 512 KiB` are returned unmodified without decoding pixels.
/// - Animated GIFs `<= 2 MiB` are returned unmodified.
/// - Unparseable small inputs (`<= 2 MiB`) are passed through unmodified so
///   exotic provider-accepted variants and minimal test fixtures keep working;
///   unparseable inputs `> 2 MiB` fail with an explicit error.
pub fn normalize_image(mime_type: &str, raw: Vec<u8>) -> Result<NormalizedImage, String> {
    if raw.is_empty() {
        return Err("image is empty".to_string());
    }
    if raw.len() > MAX_INPUT_BYTES {
        return Err(format!(
            "image is {} bytes, exceeding the {MAX_INPUT_BYTES}-byte limit",
            raw.len()
        ));
    }

    let guessed = ImageReader::new(Cursor::new(&raw))
        .with_guessed_format()
        .map_err(|e| format!("failed to inspect image format: {e}"))?;

    let mut dim_reader = guessed;
    dim_reader.limits(decode_limits());
    let (width, height) = match dim_reader.into_dimensions() {
        Ok((w, h)) if w > 0 && h > 0 => (w, h),
        Ok(_) => {
            if raw.len() <= MAX_OUTPUT_BYTES {
                return Ok(NormalizedImage {
                    mime_type: mime_type.to_owned(),
                    bytes: raw,
                });
            }
            return Err("image has zero width or height".to_string());
        }
        Err(e) => {
            if raw.len() <= MAX_OUTPUT_BYTES {
                return Ok(NormalizedImage {
                    mime_type: mime_type.to_owned(),
                    bytes: raw,
                });
            }
            return Err(format!("failed to decode oversized image: {e}"));
        }
    };

    if width.max(height) <= MAX_LONG_EDGE_PX && raw.len() <= PASSTHROUGH_MAX_BYTES {
        return Ok(NormalizedImage {
            mime_type: mime_type.to_owned(),
            bytes: raw,
        });
    }

    if mime_type == "image/gif" && raw.len() <= MAX_OUTPUT_BYTES && is_animated_gif(&raw) {
        return Ok(NormalizedImage {
            mime_type: mime_type.to_owned(),
            bytes: raw,
        });
    }

    let img = match decode_oriented_image(&raw) {
        Ok(img) => img,
        Err(e) => {
            if raw.len() <= MAX_OUTPUT_BYTES {
                return Ok(NormalizedImage {
                    mime_type: mime_type.to_owned(),
                    bytes: raw,
                });
            }
            return Err(e);
        }
    };

    let needs_resize = img.width().max(img.height()) > MAX_LONG_EDGE_PX;
    let resized = if needs_resize {
        img.resize(MAX_LONG_EDGE_PX, MAX_LONG_EDGE_PX, FilterType::Lanczos3)
    } else {
        img
    };

    let encoded = encode_webp_within_budget(&resized);
    if !needs_resize && raw.len() <= MAX_OUTPUT_BYTES && encoded.len() >= raw.len() {
        return Ok(NormalizedImage {
            mime_type: mime_type.to_owned(),
            bytes: raw,
        });
    }
    if encoded.len() > MAX_OUTPUT_BYTES {
        return Err(format!(
            "normalized image is {} bytes, exceeding the {MAX_OUTPUT_BYTES}-byte budget",
            encoded.len()
        ));
    }

    Ok(NormalizedImage {
        mime_type: "image/webp".to_owned(),
        bytes: encoded,
    })
}

fn ensure_blob_dir(work_dir: &std::fs::File) -> Result<std::fs::File, String> {
    let dir_opts = cap_primitives::fs::DirOptions::new();
    for rel in [".molecule", BLOB_DIR_REL] {
        match cap_primitives::fs::create_dir(work_dir, Path::new(rel), &dir_opts) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(format!("create {rel}: {e}")),
        }
    }
    cap_primitives::fs::open_dir(work_dir, Path::new(BLOB_DIR_REL))
        .map_err(|e| format!("open {BLOB_DIR_REL}: {e}"))
}

fn write_blob_if_missing(
    work_dir: &std::fs::File,
    sha256: &str,
    bytes: &[u8],
) -> Result<(), String> {
    let blobs_dir = ensure_blob_dir(work_dir)?;
    let target = Path::new(sha256);

    let mut read_opts = cap_primitives::fs::OpenOptions::new();
    read_opts.read(true);
    if let Ok(existing) = cap_primitives::fs::open(&blobs_dir, target, &read_opts)
        && existing
            .metadata()
            .is_ok_and(|m| m.is_file() && m.len() == bytes.len() as u64)
    {
        return Ok(());
    }

    let unique = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{sha256}.{}.{unique}.tmp", std::process::id());
    let tmp_path = Path::new(&tmp_name);

    let mut create_opts = cap_primitives::fs::OpenOptions::new();
    create_opts.write(true).create_new(true);
    let mut file = cap_primitives::fs::open(&blobs_dir, tmp_path, &create_opts)
        .map_err(|e| format!("create temp blob {tmp_name}: {e}"))?;

    if let Err(e) = file.write_all(bytes) {
        drop(file);
        let _ = cap_primitives::fs::remove_file(&blobs_dir, tmp_path);
        return Err(format!("write blob {sha256}: {e}"));
    }
    drop(file);

    if let Err(e) = cap_primitives::fs::rename(&blobs_dir, tmp_path, &blobs_dir, target) {
        let _ = cap_primitives::fs::remove_file(&blobs_dir, tmp_path);
        return Err(format!("commit blob {sha256}: {e}"));
    }
    Ok(())
}

fn read_blob_from_dir(work_dir: &std::fs::File, sha256: &str) -> Result<Option<Vec<u8>>, String> {
    let blobs_dir = match cap_primitives::fs::open_dir(work_dir, Path::new(BLOB_DIR_REL)) {
        Ok(d) => d,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("open {BLOB_DIR_REL}: {e}")),
    };
    let mut read_opts = cap_primitives::fs::OpenOptions::new();
    read_opts.read(true);
    let file = match cap_primitives::fs::open(&blobs_dir, Path::new(sha256), &read_opts) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("open blob {sha256}: {e}")),
    };
    let mut buf = Vec::new();
    let limit = (MAX_INPUT_BYTES as u64) + 1;
    file.take(limit)
        .read_to_end(&mut buf)
        .map_err(|e| format!("read blob {sha256}: {e}"))?;
    if buf.len() > MAX_INPUT_BYTES {
        return Err(format!(
            "blob {sha256} exceeds the {MAX_INPUT_BYTES}-byte limit"
        ));
    }
    Ok(Some(buf))
}

/// Normalizes `raw` and stores it content-addressed in `workspace` (or in
/// `mem_store` when `workspace` is read-only), returning the compact reference.
pub fn store_image_blob(
    workspace: &Workspace,
    mem_store: &Mutex<MemoryBlobStore>,
    mime_type: &str,
    raw: Vec<u8>,
) -> Result<ImageRefBlock, String> {
    let normalized = normalize_image(mime_type, raw)?;
    let sha256 = sha256_hex(&normalized.bytes);
    let bytes_len = normalized.bytes.len() as u64;

    match workspace.mode() {
        WorkspaceMode::ReadWrite => {
            let work_dir = workspace
                .directory()
                .map_err(|e| format!("workspace unavailable: {e}"))?;
            write_blob_if_missing(work_dir, &sha256, &normalized.bytes)?;
        }
        WorkspaceMode::ReadOnly => {
            let mut guard = mem_store.lock().expect("memory blob store lock");
            guard.insert(sha256.clone(), normalized.bytes);
        }
    }

    Ok(ImageRefBlock {
        mime_type: normalized.mime_type,
        sha256,
        bytes: bytes_len,
    })
}

/// Loads a blob by SHA-256 digest from `mem_store` or `<workspace>/.molecule/blobs/<sha256>`.
pub fn load_blob(
    workspace: &Workspace,
    mem_store: &Mutex<MemoryBlobStore>,
    sha256: &str,
) -> Result<Option<Vec<u8>>, String> {
    if !is_valid_sha256(sha256) {
        return Err(format!("invalid blob digest: {sha256:?}"));
    }
    if let Some(bytes) = mem_store
        .lock()
        .expect("memory blob store lock")
        .get(sha256)
    {
        return Ok(Some(bytes));
    }
    let work_dir = workspace
        .directory()
        .map_err(|e| format!("workspace unavailable: {e}"))?;
    read_blob_from_dir(work_dir, sha256)
}

/// Loads a blob by SHA-256 digest directly from `<work_dir>/.molecule/blobs/<sha256>`.
///
/// Used by embedders (such as `daimyo-molecule`) to resolve compact `ImageRef`
/// blocks when formatting tool-result events for UI previews.
pub fn load_workspace_blob(work_dir: &Path, sha256: &str) -> anyhow::Result<Option<Vec<u8>>> {
    if !is_valid_sha256(sha256) {
        anyhow::bail!("invalid blob digest: {sha256:?}");
    }
    let root = match std::fs::File::open(work_dir) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    read_blob_from_dir(&root, sha256).map_err(anyhow::Error::msg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageFormat, Rgba, RgbaImage};

    fn make_png(width: u32, height: u32, noisy: bool) -> Vec<u8> {
        let mut img = RgbaImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let (r, g, b) = if noisy {
                    // Deterministic high-entropy pattern so PNG compresses poorly.
                    let v = x
                        .wrapping_mul(2654435761)
                        .wrapping_add(y.wrapping_mul(2246822519));
                    ((v >> 16) as u8, (v >> 8) as u8, v as u8)
                } else {
                    ((x % 256) as u8, (y % 256) as u8, 128)
                };
                img.put_pixel(x, y, Rgba([r, g, b, 255]));
            }
        }
        let mut buf = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut buf, ImageFormat::Png)
            .expect("encode png");
        buf.into_inner()
    }

    #[test]
    fn test_small_png_passes_through_losslessly() {
        let png = make_png(640, 480, false);
        assert!(png.len() <= PASSTHROUGH_MAX_BYTES);
        let out = normalize_image("image/png", png.clone()).unwrap();
        assert_eq!(out.mime_type, "image/png");
        assert_eq!(out.bytes, png);
    }

    #[test]
    fn test_large_png_downscales_to_webp_within_1568px() {
        // 2400x1600 noisy RGBA PNG is ~15 MiB (matching a real camera PNG) and
        // stays below MAX_INPUT_BYTES while requiring downscale + WebP encode.
        let png = make_png(2400, 1600, true);
        assert!(png.len() > PASSTHROUGH_MAX_BYTES && png.len() <= MAX_INPUT_BYTES);

        let out = normalize_image("image/png", png.clone()).unwrap();
        assert_eq!(out.mime_type, "image/webp");
        assert!(
            out.bytes.len() < png.len() / 2,
            "expected substantial shrinkage: {} -> {}",
            png.len(),
            out.bytes.len()
        );
        assert!(out.bytes.len() <= MAX_OUTPUT_BYTES);

        let (w, h) = ImageReader::new(Cursor::new(&out.bytes))
            .with_guessed_format()
            .unwrap()
            .into_dimensions()
            .unwrap();
        assert_eq!(w, 1568);
        assert!(
            (1044..=1046).contains(&h),
            "expected ~1045px height, got {h}"
        );
    }

    #[test]
    fn test_oversized_input_exceeding_20mib_is_rejected() {
        let too_big = vec![0u8; MAX_INPUT_BYTES + 1];
        let err = normalize_image("image/png", too_big).unwrap_err();
        assert!(err.contains("exceeding"), "{err}");
    }

    #[test]
    fn test_store_deduplicates_on_disk_and_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let ws = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite);
        let mem = Mutex::new(MemoryBlobStore::default());
        let png = make_png(128, 128, false);

        let first = store_image_blob(&ws, &mem, "image/png", png.clone()).unwrap();
        let second = store_image_blob(&ws, &mem, "image/png", png.clone()).unwrap();
        assert_eq!(first.mime_type, second.mime_type);
        assert_eq!(first.sha256, second.sha256);
        assert_eq!(first.bytes, second.bytes);
        assert!(is_valid_sha256(&first.sha256));

        let blob_path = dir.path().join(BLOB_DIR_REL).join(&first.sha256);
        assert!(blob_path.is_file());

        let loaded = load_blob(&ws, &mem, &first.sha256).unwrap().unwrap();
        assert_eq!(loaded, png);

        let via_path = load_workspace_blob(dir.path(), &first.sha256)
            .unwrap()
            .unwrap();
        assert_eq!(via_path, png);
    }

    #[test]
    fn test_read_only_workspace_uses_memory_blob_store() {
        let dir = tempfile::tempdir().unwrap();
        let ws = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadOnly);
        let mem = Mutex::new(MemoryBlobStore::default());
        let png = make_png(64, 64, false);

        let stored = store_image_blob(&ws, &mem, "image/png", png.clone()).unwrap();
        assert!(!dir.path().join(".molecule").exists());

        let loaded = load_blob(&ws, &mem, &stored.sha256).unwrap().unwrap();
        assert_eq!(loaded, png);
    }

    #[test]
    fn test_invalid_sha256_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let ws = Workspace::new(dir.path().to_path_buf(), WorkspaceMode::ReadWrite);
        let mem = Mutex::new(MemoryBlobStore::default());

        assert!(load_blob(&ws, &mem, "../etc/passwd").is_err());
        assert!(load_blob(&ws, &mem, &"A".repeat(64)).is_err());
        assert!(load_workspace_blob(dir.path(), "../secret").is_err());
    }

    #[test]
    fn test_minimal_synthetic_jpeg_stub_passes_through() {
        let jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00".to_vec();
        let out = normalize_image("image/jpeg", jpeg.clone()).unwrap();
        assert_eq!(out.mime_type, "image/jpeg");
        assert_eq!(out.bytes, jpeg);
    }
}
