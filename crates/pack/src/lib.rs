//! `.alpk` pack container plus tile payload codecs, shared by the tiler (encode)
//! and the engine (decode). Decoding is pure Rust (ruzstd) so it runs in WASM.
//!
//! Container layout (little endian):
//! ```text
//! 0   magic  "ALPK"
//! 4   u32    version (1)
//! 8   u32    meta_len     JSON metadata
//! 12  u32    dir_len      directory bytes
//! 16  meta   (JSON, PackMeta)
//! ..  dir    n * DirEntry (29 bytes), sorted by (z, hilbert)  -> coarse to fine
//! ..  data   tile payloads; offsets are relative to data start
//! ```
//! The header + directory is fetched once (two small range requests); each tile
//! is then a single HTTP range request (CDN friendly) or a slice of a local
//! memory-mapped file (offline).

pub mod dem;
pub mod vector;
#[allow(dead_code)]
mod varint;

pub use geo::TileId;
use serde::{Deserialize, Serialize};

pub const MAGIC: &[u8; 4] = b"ALPK";
pub const VERSION: u32 = 1;
pub const PREAMBLE_LEN: usize = 16;
pub const DIR_ENTRY_LEN: usize = 29;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Layer {
    Dem,
    Imagery,
    Vector,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PackMeta {
    pub layer: Layer,
    /// Tile payload format, e.g. "dem-dq-zstd", "jpeg", "vec-baked-zstd".
    pub format: String,
    pub min_zoom: u8,
    pub max_zoom: u8,
    /// lon/lat bbox (west, south, east, north)
    pub bounds: [f64; 4],
    pub attribution: String,
    pub build: String,
}

#[derive(Copy, Clone, Debug)]
pub struct DirEntry {
    pub id: TileId,
    pub offset: u64,
    pub len: u32,
    /// Elevation range inside the tile (DEM packs; 0 otherwise). Lets the engine
    /// build bounding boxes for culling / LOD before any tile is loaded.
    pub min_h: f32,
    pub max_h: f32,
}

#[derive(Debug)]
pub enum PackError {
    BadMagic,
    Version(u32),
    Truncated,
    Meta(String),
    Codec(String),
}

impl std::fmt::Display for PackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for PackError {}

/// Parsed header + directory of a pack.
#[derive(Clone, Debug)]
pub struct PackIndex {
    pub meta: PackMeta,
    pub entries: Vec<DirEntry>,
    /// Absolute byte offset of the data section.
    pub data_start: u64,
    lookup: std::collections::HashMap<TileId, usize>,
}

impl PackIndex {
    /// Returns (meta_len + dir_len) from the 16 byte preamble.
    pub fn parse_preamble(b: &[u8]) -> Result<(usize, usize), PackError> {
        if b.len() < PREAMBLE_LEN {
            return Err(PackError::Truncated);
        }
        if &b[0..4] != MAGIC {
            return Err(PackError::BadMagic);
        }
        let v = u32::from_le_bytes(b[4..8].try_into().unwrap());
        if v != VERSION {
            return Err(PackError::Version(v));
        }
        let meta_len = u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize;
        let dir_len = u32::from_le_bytes(b[12..16].try_into().unwrap()) as usize;
        Ok((meta_len, dir_len))
    }

    /// `head` must contain at least the preamble, meta and directory.
    pub fn parse(head: &[u8]) -> Result<Self, PackError> {
        let (meta_len, dir_len) = Self::parse_preamble(head)?;
        let end = PREAMBLE_LEN + meta_len + dir_len;
        if head.len() < end {
            return Err(PackError::Truncated);
        }
        let meta: PackMeta = serde_json::from_slice(&head[PREAMBLE_LEN..PREAMBLE_LEN + meta_len])
            .map_err(|e| PackError::Meta(e.to_string()))?;
        let dir = &head[PREAMBLE_LEN + meta_len..end];
        let mut entries = Vec::with_capacity(dir.len() / DIR_ENTRY_LEN);
        for c in dir.chunks_exact(DIR_ENTRY_LEN) {
            let u32_at = |o: usize| u32::from_le_bytes(c[o..o + 4].try_into().unwrap());
            entries.push(DirEntry {
                id: TileId::new(c[0], u32_at(1), u32_at(5)),
                offset: u64::from_le_bytes(c[9..17].try_into().unwrap()),
                len: u32_at(17),
                min_h: f32::from_bits(u32_at(21)),
                max_h: f32::from_bits(u32_at(25)),
            });
        }
        let lookup = entries.iter().enumerate().map(|(i, e)| (e.id, i)).collect();
        Ok(Self { meta, entries, data_start: end as u64, lookup })
    }

    pub fn get(&self, id: &TileId) -> Option<&DirEntry> {
        self.lookup.get(id).map(|&i| &self.entries[i])
    }

    pub fn contains(&self, id: &TileId) -> bool {
        self.lookup.contains_key(id)
    }

    /// Absolute byte range of a tile in the pack file.
    pub fn byte_range(&self, e: &DirEntry) -> std::ops::Range<u64> {
        let s = self.data_start + e.offset;
        s..s + e.len as u64
    }
}

/// Builds a pack in memory. Tiles are re-sorted coarse-to-fine, Hilbert-ordered.
#[cfg(feature = "encode")]
pub struct PackWriter {
    meta: PackMeta,
    tiles: Vec<(TileId, Vec<u8>, f32, f32)>,
}

#[cfg(feature = "encode")]
impl PackWriter {
    pub fn new(meta: PackMeta) -> Self {
        Self { meta, tiles: Vec::new() }
    }

    pub fn add(&mut self, id: TileId, payload: Vec<u8>, min_h: f32, max_h: f32) {
        self.tiles.push((id, payload, min_h, max_h));
    }

    pub fn len(&self) -> usize {
        self.tiles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.tiles.sort_by_key(|(id, ..)| (id.z, id.hilbert()));
        if let (Some(a), Some(b)) = (self.tiles.first(), self.tiles.last()) {
            self.meta.min_zoom = a.0.z;
            self.meta.max_zoom = b.0.z;
        }
        let meta = serde_json::to_vec(&self.meta).unwrap();
        let mut dir = Vec::with_capacity(self.tiles.len() * DIR_ENTRY_LEN);
        let mut offset = 0u64;
        for (id, p, lo, hi) in &self.tiles {
            dir.push(id.z);
            dir.extend_from_slice(&id.x.to_le_bytes());
            dir.extend_from_slice(&id.y.to_le_bytes());
            dir.extend_from_slice(&offset.to_le_bytes());
            dir.extend_from_slice(&(p.len() as u32).to_le_bytes());
            dir.extend_from_slice(&lo.to_bits().to_le_bytes());
            dir.extend_from_slice(&hi.to_bits().to_le_bytes());
            offset += p.len() as u64;
        }
        let mut out = Vec::with_capacity(PREAMBLE_LEN + meta.len() + dir.len() + offset as usize);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        out.extend_from_slice(&(dir.len() as u32).to_le_bytes());
        out.extend_from_slice(&meta);
        out.extend_from_slice(&dir);
        for (_, p, ..) in &self.tiles {
            out.extend_from_slice(p);
        }
        out
    }
}

pub(crate) fn zstd_decode(b: &[u8]) -> Result<Vec<u8>, PackError> {
    use std::io::Read;
    let mut src = b;
    let mut dec = ruzstd::decoding::StreamingDecoder::new(&mut src).map_err(|e| PackError::Codec(e.to_string()))?;
    let mut out = Vec::new();
    dec.read_to_end(&mut out).map_err(|e| PackError::Codec(e.to_string()))?;
    Ok(out)
}

#[cfg(feature = "encode")]
pub(crate) fn zstd_encode(b: &[u8]) -> Vec<u8> {
    zstd::bulk::compress(b, 19).expect("zstd")
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_container() {
        let mut w = PackWriter::new(PackMeta {
            layer: Layer::Dem,
            format: "x".into(),
            min_zoom: 0,
            max_zoom: 0,
            bounds: [0.0; 4],
            attribution: String::new(),
            build: String::new(),
        });
        w.add(TileId::new(3, 1, 2), vec![1, 2, 3], -1.0, 5.0);
        w.add(TileId::new(1, 0, 1), vec![9], 0.0, 1.0);
        let bytes = w.finish();
        let idx = PackIndex::parse(&bytes).unwrap();
        assert_eq!(idx.entries[0].id, TileId::new(1, 0, 1)); // coarse first
        let e = idx.get(&TileId::new(3, 1, 2)).unwrap();
        let r = idx.byte_range(e);
        assert_eq!(&bytes[r.start as usize..r.end as usize], &[1, 2, 3]);
        assert_eq!(e.max_h, 5.0);
        assert_eq!(idx.meta.max_zoom, 3);
    }
}
