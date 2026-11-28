//! Zero-copy GGUF reader: mmaps the file and parses metadata + tensor table.
//! Adapted from Eriskii/erisinky (GPL-3.0-or-later) with portable OS page sizing,
//! checked bounds/overflow validation, and chunked reader helpers for discrete CUDA VRAM uploads.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Error, ErrorKind, Result};
use std::os::unix::io::AsRawFd;

pub const T_F32: u32 = 0;
pub const T_F16: u32 = 1;
pub const T_Q4_0: u32 = 2;
pub const T_Q4_1: u32 = 3;
pub const T_Q5_0: u32 = 6;
pub const T_Q5_1: u32 = 7;
pub const T_Q8_0: u32 = 8;
pub const T_Q8_1: u32 = 9;
pub const T_Q2_K: u32 = 10;
pub const T_Q3_K: u32 = 11;
pub const T_Q4_K: u32 = 12;
pub const T_Q5_K: u32 = 13;
pub const T_Q6_K: u32 = 14;
pub const T_Q8_K: u32 = 15;
pub const T_I8: u32 = 24;
pub const T_I16: u32 = 25;
pub const T_I32: u32 = 26;
pub const T_I64: u32 = 27;
pub const T_F64: u32 = 28;
pub const T_BF16: u32 = 30;

/// (bytes per block, elements per block) for standard GGML types.
pub fn try_type_block(t: u32) -> Option<(usize, usize)> {
    Some(match t {
        T_F32 | T_I32 => (4, 1),
        T_F16 | T_BF16 | T_I16 => (2, 1),
        T_I8 => (1, 1),
        T_I64 | T_F64 => (8, 1),
        T_Q4_0 => (18, 32),
        T_Q4_1 => (20, 32),
        T_Q5_0 => (22, 32),
        T_Q5_1 => (24, 32),
        T_Q8_0 => (34, 32),
        T_Q8_1 => (36, 32),
        T_Q2_K => (84, 256),
        T_Q3_K => (110, 256),
        T_Q4_K => (144, 256),
        T_Q5_K => (176, 256),
        T_Q6_K => (210, 256),
        T_Q8_K => (292, 256),
        _ => return None,
    })
}

#[allow(dead_code)]
pub fn type_block(t: u32) -> (usize, usize) {
    try_type_block(t).unwrap_or_else(|| panic!("unsupported ggml type {t}"))
}

pub fn type_name(t: u32) -> &'static str {
    match t {
        T_F32 => "F32",
        T_F16 => "F16",
        T_BF16 => "BF16",
        T_Q4_0 => "Q4_0",
        T_Q4_1 => "Q4_1",
        T_Q5_0 => "Q5_0",
        T_Q5_1 => "Q5_1",
        T_Q8_0 => "Q8_0",
        T_Q8_1 => "Q8_1",
        T_Q2_K => "Q2_K",
        T_Q3_K => "Q3_K",
        T_Q4_K => "Q4_K",
        T_Q5_K => "Q5_K",
        T_Q6_K => "Q6_K",
        T_Q8_K => "Q8_K",
        _ => "?",
    }
}

fn bad_data(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, msg.into())
}

#[derive(Debug, Clone)]
pub enum Value {
    U(u64),
    I(i64),
    F(f64),
    B(bool),
    S(String),
    AI(Vec<i64>),
    #[allow(dead_code)]
    AF(Vec<f64>),
    AS(Vec<String>),
    AB(Vec<bool>),
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub name: String,
    pub ne: Vec<u64>,
    pub ty: u32,
    /// Byte offset from the start of the file.
    pub file_off: u64,
    pub nbytes: u64,
}

impl Tensor {
    pub fn checked_row_bytes(&self) -> Result<u64> {
        let &ne0 = self
            .ne
            .first()
            .ok_or_else(|| bad_data(format!("tensor {} has 0 dimensions", self.name)))?;
        let (bs, be) = try_type_block(self.ty)
            .ok_or_else(|| bad_data(format!("tensor {} has unsupported ggml type {}", self.name, self.ty)))?;
        let be = be as u64;
        if ne0 % be != 0 {
            return Err(bad_data(format!(
                "tensor {} ne[0]={ne0} not divisible by block elements {be}",
                self.name
            )));
        }
        (ne0 / be)
            .checked_mul(bs as u64)
            .ok_or_else(|| bad_data(format!("tensor {} row_bytes overflow", self.name)))
    }

    pub fn row_bytes(&self) -> u64 {
        self.checked_row_bytes().expect("valid tensor row_bytes")
    }
}

struct MmapGuard {
    map: *mut u8,
    map_len: usize,
}

impl Drop for MmapGuard {
    fn drop(&mut self) {
        if !self.map.is_null() && self.map_len > 0 {
            unsafe {
                libc::munmap(self.map as *mut _, self.map_len);
            }
        }
    }
}

pub struct Gguf {
    _file: Option<File>,
    pub map: *mut u8,
    pub map_len: usize,
    pub file_len: usize,
    #[allow(dead_code)]
    pub data_off: u64,
    pub kv: HashMap<String, Value>,
    pub tensors: HashMap<String, Tensor>,
}

unsafe impl Send for Gguf {}
unsafe impl Sync for Gguf {}

impl Drop for Gguf {
    fn drop(&mut self) {
        if !self.map.is_null() && self.map_len > 0 {
            unsafe {
                libc::munmap(self.map as *mut _, self.map_len);
            }
        }
    }
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .p
            .checked_add(n)
            .ok_or_else(|| bad_data("GGUF cursor overflow"))?;
        if end > self.b.len() {
            return Err(bad_data(format!(
                "truncated GGUF: needed {n} bytes at offset {}, file len {}",
                self.p,
                self.b.len()
            )));
        }
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn str(&mut self) -> Result<String> {
        let n_u64 = self.u64()?;
        let n = usize::try_from(n_u64).map_err(|_| bad_data("GGUF string length overflow"))?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn scalar(&mut self, t: u32) -> Result<Value> {
        Ok(match t {
            0 => Value::U(self.u8()? as u64),
            1 => Value::I(self.u8()? as i8 as i64),
            2 => Value::U(self.u16()? as u64),
            3 => Value::I(self.u16()? as i16 as i64),
            4 => Value::U(self.u32()? as u64),
            5 => Value::I(self.u32()? as i32 as i64),
            6 => Value::F(f32::from_bits(self.u32()?) as f64),
            7 => Value::B(self.u8()? != 0),
            8 => Value::S(self.str()?),
            10 => Value::U(self.u64()?),
            11 => Value::I(self.u64()? as i64),
            12 => Value::F(f64::from_bits(self.u64()?)),
            9 => {
                let et = self.u32()?;
                let n_u64 = self.u64()?;
                let n = usize::try_from(n_u64).map_err(|_| bad_data("GGUF array length overflow"))?;
                // Prevent OOM allocation on corrupt header counts exceeding remaining file bytes
                if n > self.b.len().saturating_sub(self.p) {
                    return Err(bad_data(format!("GGUF array count {n} exceeds remaining file size")));
                }
                match et {
                    8 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n {
                            v.push(self.str()?);
                        }
                        Value::AS(v)
                    }
                    7 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n {
                            v.push(self.u8()? != 0);
                        }
                        Value::AB(v)
                    }
                    6 | 12 => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n {
                            v.push(match self.scalar(et)? {
                                Value::F(f) => f,
                                _ => 0.0,
                            });
                        }
                        Value::AF(v)
                    }
                    _ => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n {
                            v.push(match self.scalar(et)? {
                                Value::U(u) => u as i64,
                                Value::I(i) => i,
                                _ => 0,
                            });
                        }
                        Value::AI(v)
                    }
                }
            }
            _ => return Err(bad_data(format!("bad gguf value type {t}"))),
        })
    }
}

impl Gguf {
    pub fn open(path: &str) -> Result<Gguf> {
        let file = File::open(path)?;
        let file_len_u64 = file.metadata()?.len();
        if file_len_u64 == 0 {
            return Err(bad_data("empty GGUF file"));
        }
        let file_len = usize::try_from(file_len_u64)
            .map_err(|_| bad_data("GGUF file too large for address space"))?;
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
        let map_len = file_len
            .checked_add(page - 1)
            .map(|x| (x / page) * page)
            .ok_or_else(|| bad_data("GGUF mmap length overflow"))?;
        let map = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                map_len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if map == libc::MAP_FAILED {
            return Err(Error::last_os_error());
        }
        let guard = MmapGuard {
            map: map as *mut u8,
            map_len,
        };
        let bytes = unsafe { std::slice::from_raw_parts(guard.map, file_len) };
        let mut r = Rd { b: bytes, p: 0 };
        if r.take(4)? != b"GGUF" {
            return Err(bad_data("not a GGUF file (bad magic)"));
        }
        let ver = r.u32()?;
        if !(2..=3).contains(&ver) {
            return Err(bad_data(format!("unsupported GGUF version {ver} (expected 2 or 3)")));
        }
        let nt = r.u64()?;
        let nkv = r.u64()?;
        let mut kv = HashMap::new();
        for _ in 0..nkv {
            let k = r.str()?;
            let t = r.u32()?;
            let v = r.scalar(t)?;
            kv.insert(k, v);
        }
        let align = match kv.get("general.alignment") {
            Some(Value::U(a)) => *a,
            _ => 32,
        };
        if align == 0 {
            return Err(bad_data("invalid GGUF general.alignment = 0"));
        }
        let mut tl = Vec::new();
        for _ in 0..nt {
            let name = r.str()?;
            let nd = r.u32()?;
            if nd == 0 || nd > 8 {
                return Err(bad_data(format!("tensor {name} has invalid nd={nd}")));
            }
            let mut ne = Vec::with_capacity(nd as usize);
            for _ in 0..nd {
                ne.push(r.u64()?);
            }
            let ty = r.u32()?;
            let off = r.u64()?;
            let (bs, be) = try_type_block(ty)
                .ok_or_else(|| bad_data(format!("tensor {name} has unsupported ggml type {ty}")))?;
            let be = be as u64;
            if ne[0] % be != 0 {
                return Err(bad_data(format!(
                    "tensor {name} ne[0]={} not divisible by block elements {be}",
                    ne[0]
                )));
            }
            let row_bytes = (ne[0] / be)
                .checked_mul(bs as u64)
                .ok_or_else(|| bad_data(format!("tensor {name} row_bytes overflow")))?;
            let mut nbytes = row_bytes;
            for &dim in &ne[1..] {
                nbytes = nbytes
                    .checked_mul(dim)
                    .ok_or_else(|| bad_data(format!("tensor {name} nbytes overflow")))?;
            }
            tl.push(Tensor {
                name,
                ne,
                ty,
                file_off: off,
                nbytes,
            });
        }
        let cur = r.p as u64;
        let rem = cur % align;
        let data_off = if rem == 0 {
            cur
        } else {
            cur.checked_add(align - rem)
                .ok_or_else(|| bad_data("GGUF data_off overflow"))?
        };
        let mut tensors = HashMap::new();
        for mut t in tl {
            t.file_off = t
                .file_off
                .checked_add(data_off)
                .ok_or_else(|| bad_data(format!("tensor {} offset overflow", t.name)))?;
            let end = t
                .file_off
                .checked_add(t.nbytes)
                .ok_or_else(|| bad_data(format!("tensor {} end offset overflow", t.name)))?;
            if end > file_len_u64 {
                return Err(bad_data(format!(
                    "tensor {} out of bounds ({end} > {file_len_u64})",
                    t.name
                )));
            }
            tensors.insert(t.name.clone(), t);
        }
        let map_ptr = guard.map;
        let map_len_val = guard.map_len;
        std::mem::forget(guard);
        Ok(Gguf {
            _file: Some(file),
            map: map_ptr,
            map_len: map_len_val,
            file_len,
            data_off,
            kv,
            tensors,
        })
    }

    pub fn u(&self, k: &str) -> u64 {
        match self.kv.get(k) {
            Some(Value::U(u)) => *u,
            Some(Value::I(i)) => *i as u64,
            Some(Value::B(b)) => *b as u64,
            v => panic!("kv {k} not an integer: {v:?}"),
        }
    }

    pub fn f(&self, k: &str) -> f64 {
        match self.kv.get(k) {
            Some(Value::F(f)) => *f,
            _ => self.u(k) as f64,
        }
    }

    pub fn tensor(&self, name: &str) -> &Tensor {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"))
    }

    pub fn opt(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    pub fn bytes(&self, t: &Tensor) -> &[u8] {
        let start = usize::try_from(t.file_off).expect("tensor offset fits usize");
        let len = usize::try_from(t.nbytes).expect("tensor length fits usize");
        assert!(
            start.checked_add(len).is_some_and(|end| end <= self.file_len),
            "tensor {} slice out of bounds",
            t.name
        );
        unsafe { std::slice::from_raw_parts(self.map.add(start), len) }
    }

    /// Raw file descriptor for direct `pread` + `POSIX_FADV_DONTNEED` streaming into VRAM.
    pub fn raw_fd(&self) -> std::os::unix::io::RawFd {
        self._file
            .as_ref()
            .expect("GGUF backing file already released")
            .as_raw_fd()
    }

    /// Advise the OS kernel to evict cached file pages (prevents container cgroup OOM on Lambda).
    pub fn advise_dontneed(&self) {
        if !self.map.is_null() && self.map_len > 0 {
            unsafe {
                libc::madvise(self.map as *mut _, self.map_len, libc::MADV_DONTNEED);
            }
        }
        #[cfg(target_os = "linux")]
        if let Some(ref f) = self._file {
            unsafe {
                libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
            }
        }
    }

    /// Unmap the GGUF file and close its fd after weights + tokenizer have been loaded,
    /// allowing `/tmp/model.gguf` to be unlinked and immediately reclaiming container disk/page cache.
    pub fn release_backing(&mut self, evict_page_cache: bool) {
        if evict_page_cache {
            self.advise_dontneed();
        }
        if !self.map.is_null() && self.map_len > 0 {
            unsafe {
                libc::munmap(self.map as *mut _, self.map_len);
            }
            self.map = std::ptr::null_mut();
            self.map_len = 0;
        }
        self._file = None;
    }

    /// Raw slice of the entire mapped file (useful for chunked GPU weight upload).
    #[allow(dead_code)]
    pub fn raw_slice(&self) -> &[u8] {
        assert!(!self.map.is_null(), "GGUF mmap already released");
        unsafe { std::slice::from_raw_parts(self.map, self.file_len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_temp_gguf(tag: &str, bytes: &[u8]) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "inky_lambda_gguf_test_{}_{}.gguf",
            std::process::id(),
            tag
        ));
        let mut f = File::create(&p).unwrap();
        f.write_all(bytes).unwrap();
        p
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn make_gguf_header(ver: u32, nt: u64, nkv: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&ver.to_le_bytes());
        b.extend_from_slice(&nt.to_le_bytes());
        b.extend_from_slice(&nkv.to_le_bytes());
        b
    }

    #[test]
    fn test_gguf_rejects_wrapping_tensor_offset() {
        // Reproduces F7: off = 0xFFFF_FFFF_FFFF_FFF0 wraps t.file_off + data_off in release builds.
        let mut b = make_gguf_header(3, 1, 0);
        push_str(&mut b, "evil");
        b.extend_from_slice(&1u32.to_le_bytes()); // nd = 1
        b.extend_from_slice(&8u64.to_le_bytes()); // ne = [8]
        b.extend_from_slice(&T_F32.to_le_bytes());
        b.extend_from_slice(&0xFFFF_FFFF_FFFF_FFF0u64.to_le_bytes()); // wrapping offset
        b.resize(4096, 0);
        let p = write_temp_gguf("wrap_off", &b);
        let res = Gguf::open(p.to_str().unwrap());
        let _ = std::fs::remove_file(&p);
        assert!(res.is_err(), "expected wrapping tensor offset to be rejected");
    }

    #[test]
    fn test_gguf_rejects_wrapping_dims_product() {
        let mut b = make_gguf_header(3, 1, 0);
        push_str(&mut b, "huge_dims");
        b.extend_from_slice(&2u32.to_le_bytes()); // nd = 2
        b.extend_from_slice(&(1u64 << 32).to_le_bytes());
        b.extend_from_slice(&(1u64 << 32).to_le_bytes()); // product wraps u64
        b.extend_from_slice(&T_F32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.resize(4096, 0);
        let p = write_temp_gguf("wrap_dims", &b);
        let res = Gguf::open(p.to_str().unwrap());
        let _ = std::fs::remove_file(&p);
        assert!(res.is_err(), "expected overflowing tensor dims to be rejected");
    }

    #[test]
    fn test_gguf_rejects_zero_alignment() {
        let mut b = make_gguf_header(3, 0, 1);
        push_str(&mut b, "general.alignment");
        b.extend_from_slice(&10u32.to_le_bytes()); // u64
        b.extend_from_slice(&0u64.to_le_bytes());
        b.resize(256, 0);
        let p = write_temp_gguf("zero_align", &b);
        let res = Gguf::open(p.to_str().unwrap());
        let _ = std::fs::remove_file(&p);
        assert!(res.is_err(), "expected alignment=0 to be rejected");
    }

    #[test]
    fn test_gguf_valid_minimal_file() {
        let mut b = make_gguf_header(3, 1, 0);
        push_str(&mut b, "w");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&4u64.to_le_bytes());
        b.extend_from_slice(&T_F32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        let p = write_temp_gguf("valid", &b);
        let g = Gguf::open(p.to_str().unwrap()).expect("valid minimal GGUF should open");
        let t = g.tensor("w");
        assert_eq!(t.nbytes, 16);
        assert_eq!(g.bytes(t).len(), 16);
        drop(g);
        let _ = std::fs::remove_file(&p);
    }
}
