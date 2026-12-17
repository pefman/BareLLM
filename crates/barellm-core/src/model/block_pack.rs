//! Pack a [`BlockWeights`] into a byte buffer and back.
//!
//! The VRAM trunk store keeps one packed buffer per block on the device and
//! unpacks it when the decode loop asks for host slices. The pack is a
//! length-prefixed f32 dump, so a round-trip is bit-exact (including NaN
//! payloads and the sign of zero). It is not a file format: the field order
//! is this module's private sequence, versioned by a magic header.

use super::loader::BlockWeights;

const MAGIC: u32 = 0x4B4C_4254; // 'TBLK' little-endian
const VERSION: u32 = 1;

/// Serialize `block`. Required tensors are always present (possibly empty);
/// `Option` tensors use a 0 tag for `None` and a 1 tag for `Some`.
pub fn pack_block(block: &BlockWeights) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&MAGIC.to_le_bytes());
    out.extend_from_slice(&VERSION.to_le_bytes());
    push_req(&mut out, &block.hc_attn_norm);
    push_req(&mut out, &block.hc_ffn_norm);
    push_req(&mut out, &block.hc_attn_up);
    push_req(&mut out, &block.hc_ffn_up);
    push_req(&mut out, &block.hc_attn_down_inject);
    push_req(&mut out, &block.hc_ffn_down_inject);
    push_req(&mut out, &block.ffn_gate_inp);
    push_req(&mut out, &block.ffn_gate_inp_shexp);
    push_req(&mut out, &block.gate_exps);
    push_req(&mut out, &block.up_exps);
    push_req(&mut out, &block.down_exps);
    push_req(&mut out, &block.sh_gate);
    push_req(&mut out, &block.sh_up);
    push_req(&mut out, &block.sh_down);
    push_opt(&mut out, &block.attn_qkv_gate);
    push_opt(&mut out, &block.ssm_conv1d);
    push_opt(&mut out, &block.ssm_a);
    push_opt(&mut out, &block.ssm_dt_bias);
    push_opt(&mut out, &block.ssm_norm);
    push_opt(&mut out, &block.ssm_out);
    push_opt(&mut out, &block.ssm_beta_alpha);
    push_opt(&mut out, &block.attn_q);
    push_opt(&mut out, &block.attn_k);
    push_opt(&mut out, &block.attn_v);
    push_opt(&mut out, &block.attn_output);
    push_opt(&mut out, &block.attn_q_norm);
    push_opt(&mut out, &block.attn_k_norm);
    push_opt(&mut out, &block.index_q);
    push_opt(&mut out, &block.index_k);
    push_opt(&mut out, &block.index_q_norm);
    push_opt(&mut out, &block.index_k_norm);
    push_opt(&mut out, &block.ple_key);
    push_opt(&mut out, &block.ple_value);
    push_opt(&mut out, &block.ple_conv1d);
    push_opt(&mut out, &block.ple_norm_query);
    push_opt(&mut out, &block.ple_norm_key);
    push_opt(&mut out, &block.ple_norm_conv);
    push_opt(&mut out, &block.nextn_hc_head_up);
    push_opt(&mut out, &block.nextn_hc_head_down);
    push_opt(&mut out, &block.nextn_hc_head_norm);
    push_opt(&mut out, &block.nextn_enorm);
    push_opt(&mut out, &block.nextn_eh_proj);
    push_opt(&mut out, &block.nextn_hnorm);
    out
}

/// Inverse of [`pack_block`]. `Err` on a short buffer, a bad magic, or a
/// trailing byte.
pub fn unpack_block(bytes: &[u8]) -> Result<BlockWeights, String> {
    let mut r = Reader { b: bytes, i: 0 };
    let magic = r.u32()?;
    if magic != MAGIC {
        return Err(format!("block pack magic {magic:#x} != {MAGIC:#x}"));
    }
    let version = r.u32()?;
    if version != VERSION {
        return Err(format!("block pack version {version}"));
    }
    let block = BlockWeights {
        hc_attn_norm: r.req("hc_attn_norm")?,
        hc_ffn_norm: r.req("hc_ffn_norm")?,
        hc_attn_up: r.req("hc_attn_up")?,
        hc_ffn_up: r.req("hc_ffn_up")?,
        hc_attn_down_inject: r.req("hc_attn_down_inject")?,
        hc_ffn_down_inject: r.req("hc_ffn_down_inject")?,
        ffn_gate_inp: r.req("ffn_gate_inp")?,
        ffn_gate_inp_shexp: r.req("ffn_gate_inp_shexp")?,
        gate_exps: r.req("gate_exps")?,
        up_exps: r.req("up_exps")?,
        down_exps: r.req("down_exps")?,
        sh_gate: r.req("sh_gate")?,
        sh_up: r.req("sh_up")?,
        sh_down: r.req("sh_down")?,
        attn_qkv_gate: r.opt("attn_qkv_gate")?,
        ssm_conv1d: r.opt("ssm_conv1d")?,
        ssm_a: r.opt("ssm_a")?,
        ssm_dt_bias: r.opt("ssm_dt_bias")?,
        ssm_norm: r.opt("ssm_norm")?,
        ssm_out: r.opt("ssm_out")?,
        ssm_beta_alpha: r.opt("ssm_beta_alpha")?,
        attn_q: r.opt("attn_q")?,
        attn_k: r.opt("attn_k")?,
        attn_v: r.opt("attn_v")?,
        attn_output: r.opt("attn_output")?,
        attn_q_norm: r.opt("attn_q_norm")?,
        attn_k_norm: r.opt("attn_k_norm")?,
        index_q: r.opt("index_q")?,
        index_k: r.opt("index_k")?,
        index_q_norm: r.opt("index_q_norm")?,
        index_k_norm: r.opt("index_k_norm")?,
        ple_key: r.opt("ple_key")?,
        ple_value: r.opt("ple_value")?,
        ple_conv1d: r.opt("ple_conv1d")?,
        ple_norm_query: r.opt("ple_norm_query")?,
        ple_norm_key: r.opt("ple_norm_key")?,
        ple_norm_conv: r.opt("ple_norm_conv")?,
        nextn_hc_head_up: r.opt("nextn_hc_head_up")?,
        nextn_hc_head_down: r.opt("nextn_hc_head_down")?,
        nextn_hc_head_norm: r.opt("nextn_hc_head_norm")?,
        nextn_enorm: r.opt("nextn_enorm")?,
        nextn_eh_proj: r.opt("nextn_eh_proj")?,
        nextn_hnorm: r.opt("nextn_hnorm")?,
    };
    if r.i != r.b.len() {
        return Err(format!("block pack has {} trailing bytes", r.b.len() - r.i));
    }
    Ok(block)
}

fn push_req(out: &mut Vec<u8>, xs: &[f32]) {
    out.push(1);
    push_f32s(out, xs);
}

fn push_opt(out: &mut Vec<u8>, xs: &Option<Vec<f32>>) {
    match xs {
        None => out.push(0),
        Some(xs) => {
            out.push(1);
            push_f32s(out, xs);
        }
    }
}

fn push_f32s(out: &mut Vec<u8>, xs: &[f32]) {
    let n = u32::try_from(xs.len()).expect("block tensor longer than u32");
    out.extend_from_slice(&n.to_le_bytes());
    for x in xs {
        out.extend_from_slice(&x.to_bits().to_le_bytes());
    }
}

struct Reader<'a> {
    b: &'a [u8],
    i: usize,
}

impl Reader<'_> {
    fn u8(&mut self) -> Result<u8, String> {
        let b = *self.b.get(self.i).ok_or("block pack truncated")?;
        self.i += 1;
        Ok(b)
    }

    fn u32(&mut self) -> Result<u32, String> {
        let end = self.i + 4;
        let bytes: [u8; 4] = self
            .b
            .get(self.i..end)
            .ok_or("block pack truncated")?
            .try_into()
            .unwrap();
        self.i = end;
        Ok(u32::from_le_bytes(bytes))
    }

    fn req(&mut self, name: &str) -> Result<Vec<f32>, String> {
        match self.u8()? {
            1 => self.f32s(),
            tag => Err(format!("block pack field {name}: required tag {tag}")),
        }
    }

    fn opt(&mut self, name: &str) -> Result<Option<Vec<f32>>, String> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(self.f32s()?)),
            tag => Err(format!("block pack field {name}: tag {tag}")),
        }
    }

    fn f32s(&mut self) -> Result<Vec<f32>, String> {
        let n = self.u32()? as usize;
        let bytes = n.checked_mul(4).ok_or("block pack length overflow")?;
        let end = self
            .i
            .checked_add(bytes)
            .ok_or("block pack length overflow")?;
        let raw = self.b.get(self.i..end).ok_or("block pack truncated")?;
        self.i = end;
        let mut out = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(4) {
            let bits = u32::from_le_bytes(chunk.try_into().unwrap());
            out.push(f32::from_bits(bits));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_roundtrip_preserves_bits_and_absence() {
        let mut block = BlockWeights::default();
        block.hc_attn_norm = vec![1.0, -0.0];
        block.gate_exps = vec![f32::from_bits(0x7fc0_0000)];
        block.ssm_out = Some(vec![2.5, -3.0]);
        block.ple_key = Some(vec![]);
        // attn_q stays None. sh_gate stays empty.
        let packed = pack_block(&block);
        let back = unpack_block(&packed).expect("unpack");
        assert_eq!(back.hc_attn_norm[0].to_bits(), 1.0f32.to_bits());
        assert_eq!(back.hc_attn_norm[1].to_bits(), (-0.0f32).to_bits());
        assert_eq!(back.gate_exps[0].to_bits(), 0x7fc0_0000);
        assert!(back.gate_exps[0].is_nan());
        assert_eq!(back.ssm_out.as_ref().unwrap(), &vec![2.5, -3.0]);
        assert_eq!(back.ple_key.as_ref().map(Vec::len), Some(0));
        assert!(back.attn_q.is_none());
        assert!(back.sh_gate.is_empty());
        assert!(back.down_exps.is_empty());
    }

    #[test]
    fn default_block_roundtrips() {
        let block = BlockWeights::default();
        let back = unpack_block(&pack_block(&block)).unwrap();
        assert!(back.hc_attn_norm.is_empty());
        assert!(back.attn_qkv_gate.is_none());
        assert!(back.nextn_hnorm.is_none());
    }

    #[test]
    fn truncated_and_bad_magic_fail() {
        assert!(unpack_block(&[0, 1, 2]).is_err());
        let mut packed = pack_block(&BlockWeights::default());
        packed.push(0xFF);
        assert!(unpack_block(&packed).unwrap_err().contains("trailing"));
        packed[0] ^= 0xFF;
        // magic is the first field; flipping it fails before the trailing check
        // only if we don't get that far. Either error is a rejection.
        let _ = unpack_block(&packed).unwrap_err();
    }
}
