//! VRAM residency for trunk blocks and the n-gram table.
//!
//! The memory budget decides the home. When it picks VRAM, these types keep
//! the bytes on the device and materialize a host view on demand:
//! - trunk blocks are packed with `barellm_core::model::block_pack` (bit-exact
//!   f32 round-trip) and unpacked into the `BlockWeights` the decode loop
//!   already consumes;
//! - the n-gram table stays BF16. Rows are copied back and promoted with
//!   `bf16_bits_to_f32` (`bits << 16`), the same promotion as the disk gather.
//!
//! Neither path changes the arithmetic. A machine whose budget says "stream"
//! never constructs these types.

use barellm_core::dtype::bf16_bits_to_f32;
use barellm_core::model::block_pack::{pack_block, unpack_block};
use barellm_core::model::loader::{BlockWeights, PleRowSource};
use barellm_gguf::shards::LazyGguf;

use crate::device::{CudaError, DeviceBuf};

/// GGUF name of the PLE n-gram table (`loader.rs` `PLE_TENSOR_NAME`).
const PLE_TENSOR_NAME: &[u8] = b"per_layer_token_embd.weight";

/// Trunk blocks packed into device buffers, one per trunk layer.
pub struct VramTrunk {
    packs: Vec<DeviceBuf<u8>>,
    scratch: Vec<u8>,
}

impl VramTrunk {
    /// Load `n_blocks` one at a time: pack, upload, drop the host block.
    /// Peak host use is one block plus its packed copy, not the whole trunk.
    pub fn load_streaming<E, F>(n_blocks: usize, mut load_one: F) -> Result<Self, String>
    where
        E: std::fmt::Display,
        F: FnMut(usize) -> Result<BlockWeights, E>,
    {
        let mut packs = Vec::with_capacity(n_blocks);
        for bid in 0..n_blocks {
            let block = load_one(bid).map_err(|e| format!("trunk block {bid}: {e}"))?;
            let packed = pack_block(&block);
            drop(block);
            let buf = DeviceBuf::<u8>::new(packed.len())
                .map_err(|e| format!("trunk block {bid} vram alloc: {e}"))?;
            buf.upload(&packed)
                .map_err(|e| format!("trunk block {bid} vram upload: {e}"))?;
            packs.push(buf);
        }
        Ok(Self {
            packs,
            scratch: Vec::new(),
        })
    }

    /// Download block `bid` and unpack it. The scratch buffer is reused.
    pub fn materialize(&mut self, bid: usize) -> Result<BlockWeights, String> {
        let pack = self
            .packs
            .get(bid)
            .ok_or_else(|| format!("trunk block {bid} is not in VRAM"))?;
        self.scratch.resize(pack.len(), 0);
        pack.download(&mut self.scratch)
            .map_err(|e| format!("trunk block {bid} download: {e}"))?;
        unpack_block(&self.scratch)
    }
}

/// BF16 n-gram table resident in VRAM. `gather` downloads the requested rows
/// and promotes them; the f32 table is never allocated.
pub struct VramPleRows {
    row_width: usize,
    row_bytes: usize,
    row_count: usize,
    dev: DeviceBuf<u8>,
}

impl VramPleRows {
    /// Stream the tensor from the shard into a device buffer in 32 MiB chunks.
    pub fn load(lazy: &LazyGguf, embed_dim: usize) -> Result<Self, String> {
        let t = lazy
            .get(PLE_TENSOR_NAME)
            .ok_or("per_layer_token_embd.weight missing")?;
        let n = t.n_bytes.ok_or("ple tensor size unknown")? as usize;
        let row_bytes = embed_dim.checked_mul(2).ok_or("ple row width overflow")?;
        if row_bytes == 0 || n % row_bytes != 0 {
            return Err("ple tensor is not a whole number of rows".into());
        }
        let row_count = n / row_bytes;
        let dev = DeviceBuf::<u8>::new(n).map_err(|e: CudaError| format!("ple vram alloc: {e}"))?;
        let chunk = (32 * 1024 * 1024).min(n.max(1));
        let mut buf = vec![0u8; chunk];
        let mut off = 0usize;
        while off < n {
            let nread = (n - off).min(buf.len());
            lazy.read_bytes(t.shard, t.file_offset + off as u64, &mut buf[..nread])
                .map_err(|e| format!("ple read at {off}: {e}"))?;
            dev.copy_from_host_at(off, &buf[..nread])
                .map_err(|e| format!("ple upload at {off}: {e}"))?;
            off += nread;
        }
        Ok(Self {
            row_width: embed_dim,
            row_bytes,
            row_count,
            dev,
        })
    }
}

impl PleRowSource for VramPleRows {
    fn row_width(&self) -> usize {
        self.row_width
    }
    fn row_count(&self) -> usize {
        self.row_count
    }
    fn gather(&self, rows: &[usize], out: &mut [f32]) {
        assert_eq!(
            out.len(),
            rows.len() * self.row_width,
            "gather out length != rows × row_width"
        );
        let mut buf = vec![0u8; self.row_bytes];
        for (i, &r) in rows.iter().enumerate() {
            assert!(r < self.row_count, "PLE row {r} >= row_count");
            let off = r * self.row_bytes;
            self.dev
                .download_range(off, &mut buf)
                .unwrap_or_else(|e| panic!("PLE row {r} download failed: {e}"));
            let base = i * self.row_width;
            for (o, chunk) in out[base..base + self.row_width]
                .iter_mut()
                .zip(buf.chunks_exact(2))
            {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                *o = bf16_bits_to_f32(bits);
            }
        }
    }
}
