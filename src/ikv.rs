//! Phase 6: Position-free pre-compiled `.ikv` context cartridges (`IKV1` format).
//!
//! Exploits Inkling 2 Mini's NoPE + 40/48 SWA architecture (discovered by Eriskii,
//! https://eriskii.net/research/inkling-ikv):
//! - Global (full-attention) KV states have NO absolute positional encoding and can be
//!   mounted at ANY context offset or stitched across files with zero prefill.
//! - Offline 8-token BOS-stripping absorbs the initial attention sink during `pack` and
//!   drops it before saving, cutting blind multi-file stitching KL in half (`0.029 -> 0.015`).
//! - Stores KV natively in the engine's exact KV format (recommended: WHT-KV4 `--kv4`,
//!   only ~11.1 MiB per 1K tokens + 42.5 MiB SWA tail -> ~182 MiB for a 16K context),
//!   avoiding double-quantization completely.
//! - Supports local filesystem and direct S3 (`s3://...` via `s5cmd` / `aws s3 cp`) mounting.

use crate::engine::{KvMode, EXT, NCH, NKV, N_SLOT};
use crate::tokenizer::Tokenizer;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::process::Command;
use std::time::Instant;

pub const IKV_MAGIC: [u8; 8] = *b"IKV1\0\0\0\0";
pub const IKV_VERSION: u32 = 1;
pub const IKV_HEADER_BYTES: usize = 4096;
pub const DEFAULT_BOS_STRIP: usize = 8;

/// FNV-1a 64-bit hash for content fingerprinting & `/tmp` S3 cache keying.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[inline]
fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IkvHeader {
    pub version: u32,
    pub kv_mode: KvMode,
    pub n_tokens: u32,
    pub swa_len: u32,
    pub bos_stripped: u32,
    pub n_swa: u32,
    pub n_full: u32,
    pub row_bytes: u32,
    pub content_hash: u64,
    pub kv_full_off: u64,
    pub kv_full_bytes: u64,
    pub kv_swa_off: u64,
    pub kv_swa_bytes: u64,
    pub cs_off: u64,
    pub cs_bytes: u64,
    pub toks_off: u64,
    pub toks_bytes: u64,
    pub label: String,
}

impl IkvHeader {
    pub fn new(
        kv_mode: KvMode,
        n_tokens: u32,
        swa_len: u32,
        bos_stripped: u32,
        n_swa: u32,
        n_full: u32,
        content_hash: u64,
        label: String,
    ) -> Self {
        let row_bytes = kv_mode.row_bytes() as u32;
        let kv_full_bytes = n_full as u64 * 2 * NKV as u64 * n_tokens as u64 * row_bytes as u64;
        let kv_swa_bytes = n_swa as u64 * 2 * NKV as u64 * swa_len as u64 * row_bytes as u64;
        let cs_bytes = (N_SLOT * NCH * 3 * 4) as u64;
        let toks_bytes = n_tokens as u64 * 4;

        let kv_full_off = IKV_HEADER_BYTES as u64;
        let kv_swa_off = align_up(kv_full_off + kv_full_bytes, 4096);
        let cs_off = align_up(kv_swa_off + kv_swa_bytes, 4096);
        let toks_off = align_up(cs_off + cs_bytes, 4096);

        Self {
            version: IKV_VERSION,
            kv_mode,
            n_tokens,
            swa_len,
            bos_stripped,
            n_swa,
            n_full,
            row_bytes,
            content_hash,
            kv_full_off,
            kv_full_bytes,
            kv_swa_off,
            kv_swa_bytes,
            cs_off,
            cs_bytes,
            toks_off,
            toks_bytes,
            label,
        }
    }

    pub fn encode(&self) -> [u8; IKV_HEADER_BYTES] {
        let mut buf = [0u8; IKV_HEADER_BYTES];
        buf[0..8].copy_from_slice(&IKV_MAGIC);
        fn put_u32(buf: &mut [u8], off: usize, v: u32) {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        fn put_u64(buf: &mut [u8], off: usize, v: u64) {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
        put_u32(&mut buf, 8, self.version);
        put_u32(&mut buf, 12, self.kv_mode as u32);
        put_u32(&mut buf, 16, self.n_tokens);
        put_u32(&mut buf, 20, self.swa_len);
        put_u32(&mut buf, 24, self.bos_stripped);
        put_u32(&mut buf, 28, self.n_swa);
        put_u32(&mut buf, 32, self.n_full);
        put_u32(&mut buf, 36, self.row_bytes);
        put_u64(&mut buf, 40, self.content_hash);
        put_u64(&mut buf, 48, self.kv_full_off);
        put_u64(&mut buf, 56, self.kv_full_bytes);
        put_u64(&mut buf, 64, self.kv_swa_off);
        put_u64(&mut buf, 72, self.kv_swa_bytes);
        put_u64(&mut buf, 80, self.cs_off);
        put_u64(&mut buf, 88, self.cs_bytes);
        put_u64(&mut buf, 96, self.toks_off);
        put_u64(&mut buf, 104, self.toks_bytes);
        let lb = self.label.as_bytes();
        let lcap = lb.len().min(255);
        buf[112..112 + lcap].copy_from_slice(&lb[..lcap]);
        buf
    }

    pub fn decode(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < IKV_HEADER_BYTES {
            return Err(format!("truncated .ikv header ({} < {IKV_HEADER_BYTES})", buf.len()));
        }
        if buf[0..8] != IKV_MAGIC {
            return Err("invalid .ikv magic (expected IKV1)".into());
        }
        let get_u32 = |off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let get_u64 = |off: usize| u64::from_le_bytes(buf[off..off + 8].try_into().unwrap());
        let version = get_u32(8);
        if version != IKV_VERSION {
            return Err(format!("unsupported .ikv version {version} (expected {IKV_VERSION})"));
        }
        let kv_mode = match get_u32(12) {
            0 => KvMode::Fp16,
            1 => KvMode::Kv8,
            2 => KvMode::Kv4,
            other => return Err(format!("unknown .ikv kv_mode {other}")),
        };
        let n_tokens = get_u32(16);
        let swa_len = get_u32(20);
        let bos_stripped = get_u32(24);
        let n_swa = get_u32(28);
        let n_full = get_u32(32);
        let row_bytes = get_u32(36);
        let content_hash = get_u64(40);
        let kv_full_off = get_u64(48);
        let kv_full_bytes = get_u64(56);
        let kv_swa_off = get_u64(64);
        let kv_swa_bytes = get_u64(72);
        let cs_off = get_u64(80);
        let cs_bytes = get_u64(88);
        let toks_off = get_u64(96);
        let toks_bytes = get_u64(104);

        if row_bytes as usize != kv_mode.row_bytes() {
            return Err(format!(
                ".ikv row_bytes mismatch: header={row_bytes}, mode {} expects {}",
                kv_mode.name(),
                kv_mode.row_bytes()
            ));
        }
        let expected_swa = n_tokens.min(EXT as u32);
        if n_tokens == 0 || swa_len != expected_swa {
            return Err(format!(
                "invalid .ikv token/SWA lengths: n_tokens={n_tokens}, swa_len={swa_len} (expected {expected_swa})"
            ));
        }
        if n_swa == 0 || n_full == 0 || (n_swa as usize).checked_add(n_full as usize) != Some(N_SLOT) {
            return Err(format!(
                "invalid .ikv slot counts: n_swa={n_swa}, n_full={n_full} (expected sum {N_SLOT})"
            ));
        }
        let exp_full = (n_full as u64)
            .checked_mul(2)
            .and_then(|v| v.checked_mul(NKV as u64))
            .and_then(|v| v.checked_mul(n_tokens as u64))
            .and_then(|v| v.checked_mul(row_bytes as u64))
            .ok_or_else(|| "corrupt .ikv header: kv_full byte count overflow".to_string())?;
        let exp_swa = (n_swa as u64)
            .checked_mul(2)
            .and_then(|v| v.checked_mul(NKV as u64))
            .and_then(|v| v.checked_mul(swa_len as u64))
            .and_then(|v| v.checked_mul(row_bytes as u64))
            .ok_or_else(|| "corrupt .ikv header: kv_swa byte count overflow".to_string())?;
        let exp_cs = (N_SLOT * NCH * 3 * 4) as u64;
        let exp_toks = (n_tokens as u64)
            .checked_mul(4)
            .ok_or_else(|| "corrupt .ikv header: toks byte count overflow".to_string())?;
        if kv_full_bytes != exp_full || kv_swa_bytes != exp_swa || cs_bytes != exp_cs || toks_bytes != exp_toks {
            return Err("corrupt .ikv section byte counts".into());
        }
        let hdr_min = IKV_HEADER_BYTES as u64;
        if kv_full_off < hdr_min || kv_swa_off < hdr_min || cs_off < hdr_min || toks_off < hdr_min {
            return Err("corrupt .ikv section offset inside header".into());
        }
        let raw_lbl = &buf[112..368];
        let nul = raw_lbl.iter().position(|&b| b == 0).unwrap_or(raw_lbl.len());
        let label = String::from_utf8_lossy(&raw_lbl[..nul]).into_owned();

        Ok(Self {
            version,
            kv_mode,
            n_tokens,
            swa_len,
            bos_stripped,
            n_swa,
            n_full,
            row_bytes,
            content_hash,
            kv_full_off,
            kv_full_bytes,
            kv_swa_off,
            kv_swa_bytes,
            cs_off,
            cs_bytes,
            toks_off,
            toks_bytes,
            label,
        })
    }
}

pub struct IkvCartridge {
    pub header: IkvHeader,
    /// `[n_full][2 (K,V)][NKV][n_tokens][row_bytes]`
    pub kv_full: Vec<u8>,
    /// Linearized tail `[n_swa][2 (K,V)][NKV][swa_len][row_bytes]` covering `[n_tokens - swa_len .. n_tokens)`
    pub kv_swa: Vec<u8>,
    /// Final causal short-conv state `[N_SLOT][NCH][3]` f32 bytes
    pub cs: Vec<u8>,
    /// Source tokens (post-BOS-strip)
    pub toks: Vec<u32>,
}

impl IkvCartridge {
    pub fn save(&self, path: &str) -> Result<(), String> {
        let h = &self.header;
        if self.kv_full.len() as u64 != h.kv_full_bytes
            || self.kv_swa.len() as u64 != h.kv_swa_bytes
            || self.cs.len() as u64 != h.cs_bytes
            || (self.toks.len() * 4) as u64 != h.toks_bytes
        {
            return Err("IkvCartridge payload sizes do not match header".into());
        }
        let tmp_path = format!("{path}.tmp.{}", std::process::id());
        if let Some(parent) = Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
            }
        }
        let mut f = File::create(&tmp_path).map_err(|e| format!("create {tmp_path}: {e}"))?;
        let hdr_bytes = h.encode();
        f.write_all(&hdr_bytes).map_err(|e| format!("write header: {e}"))?;

        let write_padded = |f: &mut File, cur: &mut u64, target_off: u64, data: &[u8]| -> Result<(), String> {
            assert!(target_off >= *cur, "overlapping .ikv sections");
            let pad = (target_off - *cur) as usize;
            if pad > 0 {
                let zeros = vec![0u8; pad];
                f.write_all(&zeros).map_err(|e| format!("write pad: {e}"))?;
                *cur += pad as u64;
            }
            f.write_all(data).map_err(|e| format!("write section: {e}"))?;
            *cur += data.len() as u64;
            Ok(())
        };

        let mut cur = IKV_HEADER_BYTES as u64;
        write_padded(&mut f, &mut cur, h.kv_full_off, &self.kv_full)?;
        write_padded(&mut f, &mut cur, h.kv_swa_off, &self.kv_swa)?;
        write_padded(&mut f, &mut cur, h.cs_off, &self.cs)?;
        let tok_bytes: Vec<u8> = self.toks.iter().flat_map(|&t| t.to_le_bytes()).collect();
        write_padded(&mut f, &mut cur, h.toks_off, &tok_bytes)?;
        f.flush().map_err(|e| format!("flush {tmp_path}: {e}"))?;
        drop(f);
        std::fs::rename(&tmp_path, path)
            .map_err(|e| format!("rename {tmp_path} -> {path}: {e}"))?;
        Ok(())
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
        let file_len = f.metadata().map_err(|e| format!("stat {path}: {e}"))?.len();
        let mut hdr_buf = [0u8; IKV_HEADER_BYTES];
        f.read_exact(&mut hdr_buf)
            .map_err(|e| format!("read header {path}: {e}"))?;
        let header = IkvHeader::decode(&hdr_buf)?;

        let read_section = |f: &mut File, off: u64, len: u64| -> Result<Vec<u8>, String> {
            let end = off
                .checked_add(len)
                .ok_or_else(|| "section offset overflow".to_string())?;
            if end > file_len {
                return Err(format!(
                    "truncated .ikv file {path}: section end {end} > file len {file_len}"
                ));
            }
            use std::io::{Seek, SeekFrom};
            f.seek(SeekFrom::Start(off))
                .map_err(|e| format!("seek {path} to {off}: {e}"))?;
            let mut v = vec![0u8; len as usize];
            f.read_exact(&mut v)
                .map_err(|e| format!("read section {path} ({len} B @ {off}): {e}"))?;
            Ok(v)
        };

        let kv_full = read_section(&mut f, header.kv_full_off, header.kv_full_bytes)?;
        let kv_swa = read_section(&mut f, header.kv_swa_off, header.kv_swa_bytes)?;
        let cs = read_section(&mut f, header.cs_off, header.cs_bytes)?;
        let tok_raw = read_section(&mut f, header.toks_off, header.toks_bytes)?;
        let toks: Vec<u32> = tok_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        Ok(Self {
            header,
            kv_full,
            kv_swa,
            cs,
            toks,
        })
    }

    pub fn total_bytes(&self) -> usize {
        IKV_HEADER_BYTES + self.kv_full.len() + self.kv_swa.len() + self.cs.len() + self.toks.len() * 4
    }
}

/// Build an exact `n`-token neutral BOS absorber prefix (default 8 tokens) for offline BOS-stripping
/// during `inky-lambda pack`. Absorbs position-0 attention sinks before the document body begins.
pub fn bos_absorber_tokens(tk: &Tokenizer, n: usize) -> Vec<u32> {
    if n == 0 {
        return Vec::new();
    }
    let mut toks = tk.encode(
        "<|message_system|><|content_text|>Context file header padding sequence for document compilation:\n\n",
        true,
    );
    let pad_tok = tk.encode("\n", false).first().copied().unwrap_or(0);
    while toks.len() < n {
        toks.push(pad_tok);
    }
    toks.truncate(n);
    toks
}

pub fn is_complete_ikv_file(path: &str) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let Ok(meta) = f.metadata() else {
        return false;
    };
    let file_len = meta.len();
    if file_len < IKV_HEADER_BYTES as u64 {
        return false;
    }
    let mut hdr_buf = [0u8; IKV_HEADER_BYTES];
    if f.read_exact(&mut hdr_buf).is_err() {
        return false;
    }
    let Ok(h) = IkvHeader::decode(&hdr_buf) else {
        return false;
    };
    let covers = |off: u64, len: u64| off.checked_add(len).is_some_and(|end| end <= file_len);
    covers(h.kv_full_off, h.kv_full_bytes)
        && covers(h.kv_swa_off, h.kv_swa_bytes)
        && covers(h.cs_off, h.cs_bytes)
        && covers(h.toks_off, h.toks_bytes)
}

/// Resolve a local path or `s3://...` URI to a local `.ikv` file path (downloading atomically
/// via `s5cmd` or `aws s3 cp` into `/tmp/ikv_<hash>.ikv` and caching across warm invocations).
pub fn ensure_ikv_local(uri_or_path: &str) -> Result<(String, f64), String> {
    if !uri_or_path.starts_with("s3://") {
        if !Path::new(uri_or_path).exists() {
            return Err(format!(".ikv file not found: {uri_or_path}"));
        }
        return Ok((uri_or_path.to_string(), 0.0));
    }
    let key = fnv1a64(uri_or_path.as_bytes());
    let dst = format!("/tmp/ikv_{key:016x}.ikv");
    if Path::new(&dst).exists() {
        if is_complete_ikv_file(&dst) {
            return Ok((dst, 0.0));
        }
        eprintln!("[inky-lambda] removing truncated/corrupt cached .ikv {dst}; re-downloading...");
        let _ = std::fs::remove_file(&dst);
    }
    let tmp_path = format!("{dst}.part.{}", std::process::id());
    let _ = std::fs::remove_file(&tmp_path);
    let t0 = Instant::now();
    eprintln!("[inky-lambda] downloading .ikv cartridge {uri_or_path} -> {dst}...");
    let status = if Command::new("s5cmd").arg("version").output().is_ok() {
        Command::new("s5cmd")
            .args(["cp", "--concurrency", "16", "--part-size", "16", uri_or_path, &tmp_path])
            .status()
            .map_err(|e| {
                let _ = std::fs::remove_file(&tmp_path);
                format!("failed to spawn s5cmd: {e}")
            })?
    } else {
        Command::new("aws")
            .args(["s3", "cp", "--only-show-errors", uri_or_path, &tmp_path])
            .status()
            .map_err(|e| {
                let _ = std::fs::remove_file(&tmp_path);
                format!("failed to spawn aws s3 cp: {e}")
            })?
    };
    if !status.success() {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("S3 .ikv download failed ({uri_or_path} -> {dst}): exit {status}"));
    }
    if !is_complete_ikv_file(&tmp_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "downloaded .ikv cartridge from {uri_or_path} is truncated or corrupt"
        ));
    }
    std::fs::rename(&tmp_path, &dst).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!("failed to rename {tmp_path} -> {dst}: {e}")
    })?;
    let dl_ms = t0.elapsed().as_secs_f64() * 1e3;
    let sz = std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
    let mib = sz as f64 / (1u64 << 20) as f64;
    eprintln!(
        "[inky-lambda] .ikv download complete: {mib:.1} MiB in {dl_ms:.1} ms ({:.2} GiB/s)",
        (sz as f64 / (1u64 << 30) as f64) / (dl_ms / 1e3).max(1e-6)
    );
    Ok((dst, dl_ms))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ikv_header_and_cartridge_roundtrip() {
        let n_tokens = 12u32;
        let swa_len = 12u32;
        let n_swa = 40u32;
        let n_full = 8u32;
        let h = IkvHeader::new(
            KvMode::Kv4,
            n_tokens,
            swa_len,
            8,
            n_swa,
            n_full,
            fnv1a64(b"hello world"),
            "test.rs".into(),
        );
        let enc = h.encode();
        let dec = IkvHeader::decode(&enc).expect("header decode");
        assert_eq!(dec, h);
        assert_eq!(dec.kv_full_off, 4096);
        assert_eq!(dec.kv_swa_off % 4096, 0);
        assert_eq!(dec.cs_off % 4096, 0);
        assert_eq!(dec.toks_off % 4096, 0);

        let cart = IkvCartridge {
            kv_full: vec![0xAB; h.kv_full_bytes as usize],
            kv_swa: vec![0xCD; h.kv_swa_bytes as usize],
            cs: vec![0xEF; h.cs_bytes as usize],
            toks: (100..100 + n_tokens).collect(),
            header: h,
        };
        let p = std::env::temp_dir().join(format!("inky_ikv_test_{}.ikv", std::process::id()));
        let ps = p.to_str().unwrap();
        cart.save(ps).expect("save ikv");
        let loaded = IkvCartridge::load(ps).expect("load ikv");
        let _ = std::fs::remove_file(&p);

        assert_eq!(loaded.header, cart.header);
        assert_eq!(loaded.kv_full, cart.kv_full);
        assert_eq!(loaded.kv_swa, cart.kv_swa);
        assert_eq!(loaded.cs, cart.cs);
        assert_eq!(loaded.toks, cart.toks);
    }

    #[test]
    fn test_ikv_rejects_bad_magic() {
        let mut buf = [0u8; IKV_HEADER_BYTES];
        buf[0..4].copy_from_slice(b"NOPE");
        assert!(IkvHeader::decode(&buf).is_err());
    }

    #[test]
    fn test_ikv_rejects_malformed_swa_slots_and_wrapping_sizes() {
        let base = IkvHeader::new(KvMode::Kv4, 2048, EXT as u32, 8, 40, 8, 123, "ok".into());

        // 1. swa_len == 0 must be rejected (R2-11)
        let mut h_zero_swa = base.clone();
        h_zero_swa.swa_len = 0;
        h_zero_swa.kv_swa_bytes = 0;
        assert!(IkvHeader::decode(&h_zero_swa.encode()).is_err());

        // 2. swa_len < min(n_tokens, EXT) must be rejected
        let mut h_short_swa = base.clone();
        h_short_swa.swa_len = 512;
        h_short_swa.kv_swa_bytes = 40 * 2 * NKV as u64 * 512 * KvMode::Kv4.row_bytes() as u64;
        assert!(IkvHeader::decode(&h_short_swa.encode()).is_err());

        // 3. Mismatched slot counts (n_swa + n_full != N_SLOT) must be rejected
        let mut h_bad_slots = base.clone();
        h_bad_slots.n_full = 4;
        h_bad_slots.kv_full_bytes = 4 * 2 * NKV as u64 * 2048 * KvMode::Kv4.row_bytes() as u64;
        assert!(IkvHeader::decode(&h_bad_slots.encode()).is_err());

        // 4. Wrapping u64 section size product must be rejected (checked_mul)
        let mut raw = base.encode();
        raw[16..20].copy_from_slice(&u32::MAX.to_le_bytes()); // n_tokens = u32::MAX
        raw[20..24].copy_from_slice(&(EXT as u32).to_le_bytes());
        raw[28..32].copy_from_slice(&1u32.to_le_bytes()); // n_swa = 1
        raw[32..36].copy_from_slice(&u32::MAX.to_le_bytes()); // n_full = u32::MAX -> wraps u64
        assert!(IkvHeader::decode(&raw).is_err());
    }
}
