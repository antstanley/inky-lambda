//! Minimal zero-dependency wrapper over the CUDA Driver API (`libcuda.so`).
//! Mirrors the ~95-line philosophy of Eriskii/erisinky's `metal.rs`, adding
//! discrete VRAM upload helpers, CUDA Events for timing, and CUDA Graph support.
//!
//! When compiled without `nvcc` (e.g. `cargo check` on macOS), a compile-time stub
//! is provided so host logic and unit tests type-check cleanly everywhere.

use std::sync::atomic::{AtomicUsize, Ordering};

static VRAM_CAP_MIB: AtomicUsize = AtomicUsize::new(0);
static ALLOC_CUR_BYTES: AtomicUsize = AtomicUsize::new(0);
static ALLOC_PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);
#[cfg_attr(not(cuda_enabled), allow(dead_code))]
static BALLAST_BYTES: AtomicUsize = AtomicUsize::new(0);
#[cfg_attr(not(cuda_enabled), allow(dead_code))]
static CTX_OVERHEAD_BYTES: AtomicUsize = AtomicUsize::new(0);

/// Set a hard physical CUDA VRAM ceiling in MiB (enforced via `cuMemAlloc` ballast inside `Gpu::new`).
pub fn set_vram_cap_mib(mib: usize) {
    VRAM_CAP_MIB.store(mib, Ordering::Relaxed);
}

pub fn get_vram_cap_mib() -> usize {
    let v = VRAM_CAP_MIB.load(Ordering::Relaxed);
    if v > 0 {
        v
    } else {
        std::env::var("INK_VRAM_CAP_MIB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0)
    }
}

#[derive(Debug, Clone, Copy, Default)]
#[allow(dead_code)]
pub struct VramAccounting {
    pub cap_mib: usize,
    pub ballast_bytes: usize,
    pub context_overhead_bytes: usize,
    pub alloc_cur_bytes: usize,
    pub alloc_peak_bytes: usize,
    pub cu_used_excl_ballast_bytes: usize,
    pub cu_free_bytes: usize,
    pub cu_total_bytes: usize,
}

#[inline]
#[allow(dead_code)]
fn track_alloc(len: usize) {
    let cur = ALLOC_CUR_BYTES.fetch_add(len, Ordering::Relaxed) + len;
    let mut prev = ALLOC_PEAK_BYTES.load(Ordering::Relaxed);
    while cur > prev {
        match ALLOC_PEAK_BYTES.compare_exchange_weak(
            prev,
            cur,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => break,
            Err(x) => prev = x,
        }
    }
}

#[inline]
#[allow(dead_code)]
fn track_free(len: usize) {
    ALLOC_CUR_BYTES.fetch_sub(len, Ordering::Relaxed);
}

/// Device pointers passed by value to every CUDA kernel (56 bytes in constant param bank).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DevPtrs {
    pub w: u64,    // Buffer 0: quantized weights in VRAM
    pub pb: u64,   // Buffer 1: small f32 params + bf16 matrices
    pub act: u64,  // Buffer 2: f32/f16 activation arena (+ prefill arena)
    pub kv: u64,   // Buffer 3: active KV cache (either swa or full)
    pub cs: u64,   // Buffer 4: f32 causal short-conv state
    pub toks: u64, // Buffer 6: i32 token id ring/tape
    pub ctr: u64,  // Buffer 7: u32 atomic counters
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub total_vram: usize,
    pub sm_count: i32,
}

/// Fill a contiguous device-space window `[win_start, win_start + dst.len())` from `fd`
/// using sorted non-overlapping `(file_off, dev_off, nbytes)` tensor spans.
/// Zeros all inter-span alignment padding gaps and uses up to 4 parallel `pread` threads
/// for windows >= 4 MiB. Returns `Some((min_file_off, max_file_end))` read from `fd`.
#[cfg_attr(not(cuda_enabled), allow(dead_code))]
pub fn fill_span_window_from_fd(
    fd: std::os::unix::io::RawFd,
    dst: &mut [u8],
    win_start: u64,
    spans: &[(u64, u64, u64)],
    span_cursor: &mut usize,
) -> Option<(u64, u64)> {
    let win_len = dst.len();
    if win_len == 0 {
        return None;
    }
    let win_end = win_start + win_len as u64;
    while *span_cursor < spans.len() {
        let (_, dev_off, nbytes) = spans[*span_cursor];
        if dev_off + nbytes <= win_start {
            *span_cursor += 1;
        } else {
            break;
        }
    }

    const STRIPE: usize = 16 << 20; // 16 MiB stripe for parallel QD=4 NVMe pread
    let mut pieces: Vec<(u64, usize, usize)> = Vec::new();
    let mut f_min = u64::MAX;
    let mut f_max = 0u64;
    let mut idx = *span_cursor;
    while idx < spans.len() {
        let (file_off, dev_off, nbytes) = spans[idx];
        if dev_off >= win_end {
            break;
        }
        if nbytes > 0 {
            let s0 = dev_off.max(win_start);
            let s1 = (dev_off + nbytes).min(win_end);
            if s1 > s0 {
                let mut cur_f = file_off + (s0 - dev_off);
                let mut cur_b = (s0 - win_start) as usize;
                let mut rem = (s1 - s0) as usize;
                f_min = f_min.min(cur_f);
                f_max = f_max.max(cur_f + rem as u64);
                while rem > 0 {
                    let take = rem.min(STRIPE);
                    pieces.push((cur_f, cur_b, take));
                    cur_f += take as u64;
                    cur_b += take;
                    rem -= take;
                }
            }
        }
        idx += 1;
    }

    // Zero only inter-span alignment gaps and any trailing padding.
    let mut prev_end = 0usize;
    for &(_, buf_off, len) in &pieces {
        if buf_off > prev_end {
            dst[prev_end..buf_off].fill(0);
        }
        prev_end = buf_off + len;
    }
    if prev_end < win_len {
        dst[prev_end..win_len].fill(0);
    }

    if pieces.is_empty() {
        return None;
    }

    let pread_all = |file_off: u64, buf: &mut [u8]| {
        let mut done = 0usize;
        while done < buf.len() {
            let rc = unsafe {
                libc::pread(
                    fd,
                    buf.as_mut_ptr().add(done) as *mut libc::c_void,
                    buf.len() - done,
                    (file_off + done as u64) as libc::off_t,
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                panic!(
                    "pread(model_span, off={}) failed: {err}",
                    file_off + done as u64
                );
            }
            if rc == 0 {
                panic!(
                    "unexpected EOF reading model span at offset {}",
                    file_off + done as u64
                );
            }
            done += rc as usize;
        }
    };

    if win_len < (4 << 20) || pieces.len() <= 1 {
        for &(file_off, buf_off, len) in &pieces {
            pread_all(file_off, &mut dst[buf_off..buf_off + len]);
        }
    } else {
        let total_piece_bytes: usize = pieces.iter().map(|p| p.2).sum();
        let target_per_thread = total_piece_bytes.div_ceil(4).max(1);
        let mut groups: Vec<(usize, usize)> = Vec::with_capacity(4);
        let mut g_start = 0usize;
        let mut acc = 0usize;
        for (i, &(_, _, len)) in pieces.iter().enumerate() {
            acc += len;
            let remaining_slots = 4usize.saturating_sub(groups.len() + 1);
            let remaining_pieces = pieces.len() - (i + 1);
            if remaining_slots > 0 && remaining_pieces >= remaining_slots && acc >= target_per_thread
            {
                groups.push((g_start, i + 1));
                g_start = i + 1;
                acc = 0;
            }
        }
        if g_start < pieces.len() {
            groups.push((g_start, pieces.len()));
        }

        let pieces_ref = &pieces;
        std::thread::scope(|s| {
            let mut rem_dst = dst;
            let mut cur_dst_off = 0usize;
            for (g0, g1) in groups {
                let grp = &pieces_ref[g0..g1];
                let grp_start = grp[0].1;
                let grp_end = grp[grp.len() - 1].1 + grp[grp.len() - 1].2;
                let skip = grp_start - cur_dst_off;
                let (_, after_skip) = rem_dst.split_at_mut(skip);
                let take = grp_end - grp_start;
                let (part, rest) = after_skip.split_at_mut(take);
                rem_dst = rest;
                cur_dst_off = grp_end;
                s.spawn(move || {
                    for &(file_off, buf_off, len) in grp {
                        let lo = buf_off - grp_start;
                        pread_all(file_off, &mut part[lo..lo + len]);
                    }
                });
            }
        });
    }

    if f_min < f_max {
        Some((f_min, f_max))
    } else {
        None
    }
}

// =============================================================================
// Real CUDA Driver API backend (Linux + nvcc)
// =============================================================================
#[cfg(cuda_enabled)]
#[allow(dead_code)]
mod imp {
    use super::{
        get_vram_cap_mib, track_alloc, track_free, DevPtrs, DeviceInfo, VramAccounting,
        ALLOC_CUR_BYTES, ALLOC_PEAK_BYTES, BALLAST_BYTES, CTX_OVERHEAD_BYTES,
    };
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
    use std::ptr;
    use std::sync::atomic::Ordering;

    type CUresult = c_int;
    type CUdevice = c_int;
    type CUcontext = *mut c_void;
    type CUmodule = *mut c_void;
    type CUfunction = *mut c_void;
    type CUstream = *mut c_void;
    type CUevent = *mut c_void;
    type CUgraph = *mut c_void;
    type CUgraphExec = *mut c_void;
    type CUdeviceptr = u64;

    const CUDA_SUCCESS: CUresult = 0;
    const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
    const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
    const CU_LIMIT_PRINTF_FIFO_SIZE: c_int = 0x01;
    const CU_LIMIT_MALLOC_HEAP_SIZE: c_int = 0x02;
    const CU_STREAM_NON_BLOCKING: c_uint = 1;
    const CU_EVENT_DEFAULT: c_uint = 0;
    const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;
    const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
    const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
    const CU_MEMHOSTREGISTER_DEVICEMAP: c_uint = 0x02;

    extern "C" {
        fn cuInit(flags: c_uint) -> CUresult;
        fn cuDeviceGetCount(count: *mut c_int) -> CUresult;
        fn cuDeviceGet(device: *mut CUdevice, ordinal: c_int) -> CUresult;
        fn cuDeviceGetName(name: *mut c_char, len: c_int, dev: CUdevice) -> CUresult;
        fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CUdevice) -> CUresult;
        fn cuDeviceGetAttribute(pi: *mut c_int, attrib: c_int, dev: CUdevice) -> CUresult;
        fn cuCtxCreate_v2(pctx: *mut CUcontext, flags: c_uint, dev: CUdevice) -> CUresult;
        fn cuCtxDestroy_v2(ctx: CUcontext) -> CUresult;
        fn cuCtxSetLimit(limit: c_int, value: usize) -> CUresult;
        fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult;
        fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
        fn cuModuleUnload(module: CUmodule) -> CUresult;
        fn cuModuleGetFunction(
            hfunc: *mut CUfunction,
            hmod: CUmodule,
            name: *const c_char,
        ) -> CUresult;
        fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
        fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult;
        fn cuMemHostAlloc(pp: *mut *mut c_void, bytesize: usize, flags: c_uint) -> CUresult;
        fn cuMemHostGetDevicePointer_v2(
            pdptr: *mut CUdeviceptr,
            p: *mut c_void,
            flags: c_uint,
        ) -> CUresult;
        fn cuMemHostRegister_v2(p: *mut c_void, bytesize: usize, flags: c_uint) -> CUresult;
        fn cuMemHostUnregister(p: *mut c_void) -> CUresult;
        fn cuMemFreeHost(p: *mut c_void) -> CUresult;
        fn cuMemcpyHtoDAsync_v2(
            dst: CUdeviceptr,
            src: *const c_void,
            bytecount: usize,
            stream: CUstream,
        ) -> CUresult;
        fn cuMemcpyDtoHAsync_v2(
            dst: *mut c_void,
            src: CUdeviceptr,
            bytecount: usize,
            stream: CUstream,
        ) -> CUresult;
        fn cuMemcpyDtoDAsync_v2(
            dst: CUdeviceptr,
            src: CUdeviceptr,
            bytecount: usize,
            stream: CUstream,
        ) -> CUresult;
        fn cuMemsetD8Async(
            dst: CUdeviceptr,
            uc: u8,
            n: usize,
            stream: CUstream,
        ) -> CUresult;
        fn cuStreamCreate(phstream: *mut CUstream, flags: c_uint) -> CUresult;
        fn cuStreamDestroy_v2(stream: CUstream) -> CUresult;
        fn cuStreamSynchronize(stream: CUstream) -> CUresult;
        fn cuLaunchKernel(
            f: CUfunction,
            grid_x: c_uint,
            grid_y: c_uint,
            grid_z: c_uint,
            block_x: c_uint,
            block_y: c_uint,
            block_z: c_uint,
            shared_mem_bytes: c_uint,
            stream: CUstream,
            kernel_params: *mut *mut c_void,
            extra: *mut *mut c_void,
        ) -> CUresult;
        fn cuEventCreate(phevent: *mut CUevent, flags: c_uint) -> CUresult;
        fn cuEventDestroy_v2(event: CUevent) -> CUresult;
        fn cuEventRecord(event: CUevent, stream: CUstream) -> CUresult;
        fn cuEventSynchronize(event: CUevent) -> CUresult;
        fn cuEventElapsedTime(ms: *mut f32, start: CUevent, end: CUevent) -> CUresult;
        fn cuStreamBeginCapture_v2(stream: CUstream, mode: c_int) -> CUresult;
        fn cuStreamEndCapture(stream: CUstream, graph: *mut CUgraph) -> CUresult;
        fn cuGraphInstantiateWithFlags(
            exec: *mut CUgraphExec,
            graph: CUgraph,
            flags: u64,
        ) -> CUresult;
        fn cuGraphLaunch(exec: CUgraphExec, stream: CUstream) -> CUresult;
        fn cuGraphDestroy(graph: CUgraph) -> CUresult;
        fn cuGraphExecDestroy(exec: CUgraphExec) -> CUresult;
        fn cuGetErrorName(err: CUresult, pstr: *mut *const c_char) -> CUresult;
    }

    #[inline]
    fn check(res: CUresult, ctx: &str) {
        if res != CUDA_SUCCESS {
            let mut p: *const c_char = ptr::null();
            let name = unsafe {
                if cuGetErrorName(res, &mut p) == CUDA_SUCCESS && !p.is_null() {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                } else {
                    format!("CUresult({res})")
                }
            };
            panic!("CUDA error in {ctx}: {name}");
        }
    }

    pub struct Buf {
        pub ptr: CUdeviceptr,
        pub len: usize,
    }

    impl Buf {
        pub fn len(&self) -> usize {
            self.len
        }
    }

    impl Drop for Buf {
        fn drop(&mut self) {
            if self.ptr != 0 {
                track_free(self.len);
                unsafe {
                    let _ = cuMemFree_v2(self.ptr);
                }
            }
        }
    }

    pub struct PinnedBuf {
        pub ptr: *mut u8,
        pub dev_ptr: u64,
        pub len: usize,
    }

    impl PinnedBuf {
        pub fn len(&self) -> usize {
            self.len
        }
        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    impl Drop for PinnedBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    let _ = cuMemFreeHost(self.ptr as *mut c_void);
                }
            }
        }
    }

    /// Pageable host `Vec<u8>` registered with `CU_MEMHOSTREGISTER_DEVICEMAP` for zero-copy
    /// GPU PCIe access. Unregisters safely in `Drop` before `data` is freed.
    pub struct RegisteredHostBuf {
        pub dev_ptr: u64,
        registered: bool,
        data: Vec<u8>,
    }

    impl RegisteredHostBuf {
        pub fn len(&self) -> usize {
            self.data.len()
        }
        pub fn as_slice(&self) -> &[u8] {
            &self.data
        }
    }

    impl Drop for RegisteredHostBuf {
        fn drop(&mut self) {
            if self.registered && !self.data.is_empty() {
                unsafe {
                    let _ = cuMemHostUnregister(self.data.as_mut_ptr() as *mut c_void);
                }
                self.registered = false;
            }
        }
    }

    pub struct Event {
        ev: CUevent,
    }

    impl Event {
        pub fn new() -> Self {
            let mut ev: CUevent = ptr::null_mut();
            unsafe { check(cuEventCreate(&mut ev, CU_EVENT_DEFAULT), "cuEventCreate") };
            Event { ev }
        }
        pub fn record(&self, gpu: &Gpu) {
            unsafe { check(cuEventRecord(self.ev, gpu.stream), "cuEventRecord") };
        }
        pub fn sync(&self) {
            unsafe { check(cuEventSynchronize(self.ev), "cuEventSynchronize") };
        }
        pub fn elapsed_ms(&self, start: &Event) -> f64 {
            let mut ms = 0.0f32;
            unsafe {
                check(
                    cuEventElapsedTime(&mut ms, start.ev, self.ev),
                    "cuEventElapsedTime",
                )
            };
            ms as f64
        }
    }

    impl Drop for Event {
        fn drop(&mut self) {
            if !self.ev.is_null() {
                unsafe {
                    let _ = cuEventDestroy_v2(self.ev);
                }
            }
        }
    }

    pub struct CudaGraph {
        graph: CUgraph,
        exec: CUgraphExec,
    }

    impl CudaGraph {
        pub fn launch(&self, gpu: &Gpu) {
            unsafe { check(cuGraphLaunch(self.exec, gpu.stream), "cuGraphLaunch") };
        }
    }

    impl Drop for CudaGraph {
        fn drop(&mut self) {
            unsafe {
                if !self.exec.is_null() {
                    let _ = cuGraphExecDestroy(self.exec);
                }
                if !self.graph.is_null() {
                    let _ = cuGraphDestroy(self.graph);
                }
            }
        }
    }

    pub struct Gpu {
        pub info: DeviceInfo,
        ctx: CUcontext,
        module: CUmodule,
        pub stream: CUstream,
        funcs: RefCell<HashMap<String, CUfunction>>,
        ballast_ptr: CUdeviceptr,
        ballast_len: usize,
    }

    fn ensure_lazy_module_loading() {
        if std::env::var_os("CUDA_MODULE_LOADING").is_none() {
            // Set before the first cuInit(0) call so CUDA activates lazy kernel
            // loading and avoids faulting unused multi-arch fatbin kernels into VRAM.
            let key = CString::new("CUDA_MODULE_LOADING").unwrap();
            let val = CString::new("LAZY").unwrap();
            unsafe {
                libc::setenv(key.as_ptr(), val.as_ptr(), 0);
            }
        }
    }

    impl Gpu {
        pub fn probe_device(ordinal: i32) -> DeviceInfo {
            ensure_lazy_module_loading();
            unsafe {
                check(cuInit(0), "cuInit");
                let mut count = 0;
                check(cuDeviceGetCount(&mut count), "cuDeviceGetCount");
                assert!(count > ordinal, "no CUDA device #{ordinal} (found {count})");
                let mut dev = 0;
                check(cuDeviceGet(&mut dev, ordinal), "cuDeviceGet");
                let mut name_buf = [0 as c_char; 256];
                check(
                    cuDeviceGetName(name_buf.as_mut_ptr(), 256, dev),
                    "cuDeviceGetName",
                );
                let name = CStr::from_ptr(name_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned();
                let mut total_vram = 0usize;
                check(cuDeviceTotalMem_v2(&mut total_vram, dev), "cuDeviceTotalMem");
                let mut sm_major = 0;
                let mut sm_minor = 0;
                let mut sm_count = 0;
                check(
                    cuDeviceGetAttribute(
                        &mut sm_major,
                        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                        dev,
                    ),
                    "sm_major",
                );
                check(
                    cuDeviceGetAttribute(
                        &mut sm_minor,
                        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                        dev,
                    ),
                    "sm_minor",
                );
                check(
                    cuDeviceGetAttribute(
                        &mut sm_count,
                        CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                        dev,
                    ),
                    "sm_count",
                );
                DeviceInfo {
                    name,
                    sm_major,
                    sm_minor,
                    total_vram,
                    sm_count,
                }
            }
        }

        pub fn new(fatbin: &[u8], kernels: &[&str]) -> Gpu {
            assert!(!fatbin.is_empty(), "empty CUDA fatbin");
            ensure_lazy_module_loading();
            let ordinal: i32 = std::env::var("INK_GPU")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let info = Self::probe_device(ordinal);
            unsafe {
                let mut dev = 0;
                check(cuDeviceGet(&mut dev, ordinal), "cuDeviceGet");
                let mut ctx: CUcontext = ptr::null_mut();
                check(cuCtxCreate_v2(&mut ctx, 0, dev), "cuCtxCreate");
                // Trim unused driver-reserved context heaps (no kernel uses device printf or malloc).
                // Check return codes gracefully: some drivers reject 0 and accept 1 (rounded to minimum).
                for lim in [CU_LIMIT_PRINTF_FIFO_SIZE, CU_LIMIT_MALLOC_HEAP_SIZE] {
                    if cuCtxSetLimit(lim, 0) != CUDA_SUCCESS {
                        let _ = cuCtxSetLimit(lim, 1);
                    }
                }
                let mut module: CUmodule = ptr::null_mut();
                // Copy fatbin into an 8-byte aligned buffer so cuModuleLoadData never
                // sees an unaligned pointer from include_bytes!().
                let mut aligned = vec![0u64; fatbin.len().div_ceil(8)];
                std::ptr::copy_nonoverlapping(
                    fatbin.as_ptr(),
                    aligned.as_mut_ptr() as *mut u8,
                    fatbin.len(),
                );
                check(
                    cuModuleLoadData(&mut module, aligned.as_ptr() as *const c_void),
                    "cuModuleLoadData",
                );
                let mut stream: CUstream = ptr::null_mut();
                check(
                    cuStreamCreate(&mut stream, CU_STREAM_NON_BLOCKING),
                    "cuStreamCreate",
                );
                // Resolve ONLY the active model's required kernel list BEFORE measuring
                // ctx_overhead and pinning ballast_ptr so required kernels are already
                // accounted inside ctx_overhead while unused Q4_K / EMEANS / multi-lane
                // kernels stay unloaded at 0 B under CUDA_MODULE_LOADING=LAZY.
                let mut funcs: HashMap<String, CUfunction> = HashMap::with_capacity(kernels.len());
                for &name in kernels {
                    if funcs.contains_key(name) {
                        continue;
                    }
                    let cname = CString::new(name).unwrap();
                    let mut f: CUfunction = ptr::null_mut();
                    check(
                        cuModuleGetFunction(&mut f, module, cname.as_ptr()),
                        &format!("cuModuleGetFunction({name})"),
                    );
                    funcs.insert(name.to_string(), f);
                }
                let (mut free0, mut total0) = (0usize, 0usize);
                check(cuMemGetInfo_v2(&mut free0, &mut total0), "cuMemGetInfo(init)");
                let ctx_overhead = total0.saturating_sub(free0);
                CTX_OVERHEAD_BYTES.store(ctx_overhead, Ordering::Relaxed);
                let cap_mib = get_vram_cap_mib();
                let mut ballast_ptr: CUdeviceptr = 0;
                let mut ballast_len: usize = 0;
                if cap_mib > 0 {
                    let cap_bytes = cap_mib * (1usize << 20);
                    if ctx_overhead >= cap_bytes {
                        panic!(
                            "CUDA VRAM cap {cap_mib} MiB is smaller than CUDA context/module overhead ({:.1} MiB)",
                            ctx_overhead as f64 / 1_048_576.0
                        );
                    }
                    let allow_free = cap_bytes - ctx_overhead;
                    if free0 > allow_free {
                        let want = (free0 - allow_free) & !0xFFFusize;
                        if want > 0 {
                            check(
                                cuMemAlloc_v2(&mut ballast_ptr, want),
                                &format!("cuMemAlloc(vram_cap_ballast={want})"),
                            );
                            ballast_len = want;
                        }
                    }
                    BALLAST_BYTES.store(ballast_len, Ordering::Relaxed);
                    let (mut free1, mut total1) = (0usize, 0usize);
                    check(cuMemGetInfo_v2(&mut free1, &mut total1), "cuMemGetInfo(post-ballast)");
                    eprintln!(
                        "[inky-lambda] HARD CUDA VRAM CAP = {cap_mib} MiB (ballast={:.1} MiB, ctx_overhead={:.1} MiB, hardware_free_remaining={:.1} MiB)",
                        ballast_len as f64 / 1_048_576.0,
                        ctx_overhead as f64 / 1_048_576.0,
                        free1 as f64 / 1_048_576.0
                    );
                } else {
                    BALLAST_BYTES.store(0, Ordering::Relaxed);
                }
                Gpu {
                    info,
                    ctx,
                    module,
                    stream,
                    funcs: RefCell::new(funcs),
                    ballast_ptr,
                    ballast_len,
                }
            }
        }

        pub fn preload(&self, kernels: &[&str]) {
            for &k in kernels {
                let _ = self.func(k);
            }
        }

        pub fn free_vram(&self) -> (usize, usize) {
            let (mut free, mut total) = (0usize, 0usize);
            unsafe { check(cuMemGetInfo_v2(&mut free, &mut total), "cuMemGetInfo") };
            (free, total)
        }

        pub fn vram_accounting(&self) -> VramAccounting {
            let (free, total) = self.free_vram();
            let ballast = BALLAST_BYTES.load(Ordering::Relaxed);
            let used_total = total.saturating_sub(free);
            VramAccounting {
                cap_mib: get_vram_cap_mib(),
                ballast_bytes: ballast,
                context_overhead_bytes: CTX_OVERHEAD_BYTES.load(Ordering::Relaxed),
                alloc_cur_bytes: ALLOC_CUR_BYTES.load(Ordering::Relaxed),
                alloc_peak_bytes: ALLOC_PEAK_BYTES.load(Ordering::Relaxed),
                cu_used_excl_ballast_bytes: used_total.saturating_sub(ballast),
                cu_free_bytes: free,
                cu_total_bytes: total,
            }
        }

        pub fn func(&self, name: &str) -> CUfunction {
            if let Some(&f) = self.funcs.borrow().get(name) {
                return f;
            }
            let cname = CString::new(name).unwrap();
            let mut f: CUfunction = ptr::null_mut();
            unsafe {
                check(
                    cuModuleGetFunction(&mut f, self.module, cname.as_ptr()),
                    &format!("cuModuleGetFunction({name})"),
                );
            }
            self.funcs.borrow_mut().insert(name.to_string(), f);
            f
        }

        pub fn buffer(&self, len: usize) -> Buf {
            let len = len.max(16);
            let mut ptr: CUdeviceptr = 0;
            unsafe {
                check(cuMemAlloc_v2(&mut ptr, len), &format!("cuMemAlloc({len})"));
            }
            track_alloc(len);
            Buf { ptr, len }
        }

        pub fn buffer_zeroed(&self, len: usize) -> Buf {
            let b = self.buffer(len);
            self.zero_async(&b);
            self.sync();
            b
        }

        pub fn buffer_with(&self, data: &[u8]) -> Buf {
            let b = self.buffer(data.len());
            if !data.is_empty() {
                self.upload_at(&b, 0, data);
            }
            b
        }

        /// Upload a large weight file (e.g. 16.28 GiB GGUF) directly from `fd` into GPU VRAM
        /// using double-buffered 64 MiB pinned host staging + 4-thread parallel `pread` + async H2D DMA.
        /// When `drop_page_cache` is true (auto-enabled on AWS Lambda), evicts read chunks via
        /// `POSIX_FADV_DONTNEED` so container cgroup memory stays < 256 MiB (eliminating 8 GiB OOMs)
        /// while parallel QD=4 `pread` saturates local NVMe bandwidth (~2-5 GiB/s).
        pub fn buffer_streamed_fd(
            &self,
            fd: std::os::unix::io::RawFd,
            len: usize,
            drop_page_cache: bool,
        ) -> Buf {
            let b = self.buffer(len);
            if len == 0 {
                return b;
            }
            let chunk = (64usize << 20).min(len);
            let mut stg = [self.pinned(chunk), self.pinned(chunk)];
            let ev = [Event::new(), Event::new()];
            let mut in_flight = [false, false];
            let mut slot = 0usize;
            let mut off = 0usize;

            while off < len {
                let n = chunk.min(len - off);
                if in_flight[slot] {
                    ev[slot].sync();
                    in_flight[slot] = false;
                }
                // Parallel 4-thread pread (16 MiB stripes) to saturate NVMe queue depth even cold
                let dst_slice = &mut stg[slot].as_mut_slice()[..n];
                let n_threads = if n >= (4 << 20) { 4usize } else { 1usize };
                let stripe = (n.div_ceil(n_threads)).div_ceil(4096) * 4096;
                std::thread::scope(|s| {
                    let mut rem = dst_slice;
                    let mut cur_off = off;
                    while !rem.is_empty() {
                        let take = stripe.min(rem.len());
                        let (part, rest) = rem.split_at_mut(take);
                        rem = rest;
                        let part_off = cur_off;
                        cur_off += take;
                        s.spawn(move || {
                            let mut done = 0usize;
                            while done < part.len() {
                                let rc = unsafe {
                                    libc::pread(
                                        fd,
                                        part.as_mut_ptr().add(done) as *mut libc::c_void,
                                        part.len() - done,
                                        (part_off + done) as libc::off_t,
                                    )
                                };
                                if rc < 0 {
                                    let err = std::io::Error::last_os_error();
                                    if err.kind() == std::io::ErrorKind::Interrupted {
                                        continue;
                                    }
                                    panic!("pread(model, off={}) failed: {err}", part_off + done);
                                }
                                if rc == 0 {
                                    panic!("unexpected EOF reading model at offset {}", part_off + done);
                                }
                                done += rc as usize;
                            }
                        });
                    }
                });
                if drop_page_cache {
                    #[cfg(target_os = "linux")]
                    unsafe {
                        libc::posix_fadvise(
                            fd,
                            off as libc::off_t,
                            n as libc::off_t,
                            libc::POSIX_FADV_DONTNEED,
                        );
                    }
                }
                unsafe {
                    check(
                        cuMemcpyHtoDAsync_v2(
                            b.ptr + off as u64,
                            stg[slot].ptr as *const c_void,
                            n,
                            self.stream,
                        ),
                        "cuMemcpyHtoDAsync(streamed_fd)",
                    );
                }
                ev[slot].record(self);
                in_flight[slot] = true;
                slot ^= 1;
                off += n;
            }
            self.sync();
            b
        }

        /// Stream compacted non-overlapping `(file_off, dev_off, nbytes)` tensor spans from `fd`
        /// into a single contiguous VRAM buffer of `total_bytes`, using double-buffered 64 MiB
        /// pinned host staging + 4-thread parallel `pread` + async H2D DMA.
        /// `spans` MUST be sorted by `dev_off` ascending with non-overlapping `[dev_off, dev_off+nbytes)`.
        pub fn buffer_streamed_spans_fd(
            &self,
            fd: std::os::unix::io::RawFd,
            spans: &[(u64, u64, u64)],
            total_bytes: usize,
            drop_page_cache: bool,
        ) -> Buf {
            let b = self.buffer(total_bytes);
            if total_bytes == 0 {
                return b;
            }
            let chunk = (64usize << 20).min(total_bytes);
            let mut stg = [self.pinned(chunk), self.pinned(chunk)];
            let ev = [Event::new(), Event::new()];
            let mut in_flight = [false, false];
            let mut slot = 0usize;
            let mut win_start = 0usize;
            let mut span_cursor = 0usize;

            while win_start < total_bytes {
                let win_len = chunk.min(total_bytes - win_start);
                if in_flight[slot] {
                    ev[slot].sync();
                    in_flight[slot] = false;
                }
                let dst_slice = &mut stg[slot].as_mut_slice()[..win_len];
                let file_range = super::fill_span_window_from_fd(
                    fd,
                    dst_slice,
                    win_start as u64,
                    spans,
                    &mut span_cursor,
                );
                if drop_page_cache {
                    if let Some((f_min, f_max)) = file_range {
                        if f_max > f_min {
                            #[cfg(target_os = "linux")]
                            unsafe {
                                libc::posix_fadvise(
                                    fd,
                                    f_min as libc::off_t,
                                    (f_max - f_min) as libc::off_t,
                                    libc::POSIX_FADV_DONTNEED,
                                );
                            }
                        }
                    }
                }
                unsafe {
                    check(
                        cuMemcpyHtoDAsync_v2(
                            b.ptr + win_start as u64,
                            stg[slot].ptr as *const c_void,
                            win_len,
                            self.stream,
                        ),
                        "cuMemcpyHtoDAsync(streamed_spans_fd)",
                    );
                }
                ev[slot].record(self);
                in_flight[slot] = true;
                slot ^= 1;
                win_start += win_len;
            }
            self.sync();
            b
        }

        /// Upload a large in-memory slice in 64 MiB pinned chunks.
        pub fn buffer_streamed(&self, data: &[u8]) -> Buf {
            let b = self.buffer(data.len());
            let chunk = 64usize << 20;
            let mut stg = self.pinned(chunk.min(data.len().max(16)));
            let mut off = 0usize;
            while off < data.len() {
                let n = chunk.min(data.len() - off);
                stg.as_mut_slice()[..n].copy_from_slice(&data[off..off + n]);
                unsafe {
                    check(
                        cuMemcpyHtoDAsync_v2(
                            b.ptr + off as u64,
                            stg.ptr as *const c_void,
                            n,
                            self.stream,
                        ),
                        "cuMemcpyHtoDAsync(streamed)",
                    );
                }
                self.sync();
                off += n;
            }
            b
        }

        pub fn pinned(&self, len: usize) -> PinnedBuf {
            let len = len.max(16);
            let mut p: *mut c_void = ptr::null_mut();
            let mut dptr: CUdeviceptr = 0;
            unsafe {
                check(
                    cuMemHostAlloc(&mut p, len, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP),
                    "cuMemHostAlloc",
                );
                check(
                    cuMemHostGetDevicePointer_v2(&mut dptr, p, 0),
                    "cuMemHostGetDevicePointer",
                );
            }
            PinnedBuf {
                ptr: p as *mut u8,
                dev_ptr: dptr,
                len,
            }
        }

        /// Register an existing pageable `Vec<u8>` for zero-copy GPU PCIe access (UVA device map).
        pub fn register_host_vec(&self, mut data: Vec<u8>) -> RegisteredHostBuf {
            if data.is_empty() {
                return RegisteredHostBuf {
                    dev_ptr: 0,
                    registered: false,
                    data,
                };
            }
            let mut dptr: CUdeviceptr = 0;
            unsafe {
                check(
                    cuMemHostRegister_v2(
                        data.as_mut_ptr() as *mut c_void,
                        data.len(),
                        CU_MEMHOSTREGISTER_DEVICEMAP,
                    ),
                    "cuMemHostRegister",
                );
                check(
                    cuMemHostGetDevicePointer_v2(&mut dptr, data.as_mut_ptr() as *mut c_void, 0),
                    "cuMemHostGetDevicePointer(registered)",
                );
            }
            RegisteredHostBuf {
                dev_ptr: dptr,
                registered: true,
                data,
            }
        }

        /// Stream-ordered host-to-device copy (syncs `self.stream` so `src` may be freed on return
        /// and subsequent kernels on `self.stream` observe the write without touching legacy stream 0).
        pub fn upload_at(&self, dst: &Buf, dst_off: usize, src: &[u8]) {
            assert!(
                dst_off.checked_add(src.len()).is_some_and(|end| end <= dst.len),
                "upload_at out of bounds: dst_off={dst_off} len={} dst.len={}",
                src.len(),
                dst.len
            );
            if src.is_empty() {
                return;
            }
            unsafe {
                check(
                    cuMemcpyHtoDAsync_v2(
                        dst.ptr + dst_off as u64,
                        src.as_ptr() as *const c_void,
                        src.len(),
                        self.stream,
                    ),
                    "cuMemcpyHtoDAsync(at)",
                );
            }
            self.sync();
        }

        /// Strided direct-DMA upload from pageable host RAM into VRAM using a reusable
        /// double-buffered pinned host staging ring (`stg[0..2]`). Eliminates temporary
        /// VRAM allocation and GPU slice-copy while overlapping parallel CPU memcpy with
        /// PCIe Gen4 H2D DMA.
        #[allow(clippy::too_many_arguments)]
        pub fn upload_strided_staged_pinned(
            &self,
            dst: &Buf,
            dst_row_bytes: usize,
            dst_col_off: usize,
            src: &[u8],
            src_row_bytes: usize,
            src_col_off: usize,
            copy_bytes: usize,
            n_rows: usize,
            stg: &mut [PinnedBuf; 2],
        ) {
            if n_rows == 0 || copy_bytes == 0 {
                return;
            }
            assert!(
                src_col_off + copy_bytes <= src_row_bytes
                    && n_rows * src_row_bytes <= src.len(),
                "upload_strided_staged_pinned src out of bounds"
            );
            assert!(
                dst_col_off + copy_bytes <= dst_row_bytes
                    && n_rows * dst_row_bytes <= dst.len,
                "upload_strided_staged_pinned dst out of bounds"
            );
            let cap = stg[0].len.min(stg[1].len);
            assert!(cap > 0, "staging buffer empty");
            let ev = [Event::new(), Event::new()];
            let mut in_flight = [false, false];
            let mut slot = 0usize;

            for r in 0..n_rows {
                let s_base = r * src_row_bytes + src_col_off;
                let d_base = r * dst_row_bytes + dst_col_off;
                let mut off = 0usize;
                while off < copy_bytes {
                    let n = cap.min(copy_bytes - off);
                    if in_flight[slot] {
                        ev[slot].sync();
                        in_flight[slot] = false;
                    }
                    let src_slice = &src[s_base + off..s_base + off + n];
                    let dst_slice = &mut stg[slot].as_mut_slice()[..n];
                    if n >= (4 << 20) {
                        let n_threads = 4usize;
                        let stripe = (n.div_ceil(n_threads)).div_ceil(64) * 64;
                        std::thread::scope(|sc| {
                            let mut srem = src_slice;
                            let mut drem = dst_slice;
                            while !srem.is_empty() {
                                let take = stripe.min(srem.len());
                                let (sp, sr) = srem.split_at(take);
                                let (dp, dr) = drem.split_at_mut(take);
                                srem = sr;
                                drem = dr;
                                sc.spawn(move || dp.copy_from_slice(sp));
                            }
                        });
                    } else {
                        dst_slice.copy_from_slice(src_slice);
                    }
                    unsafe {
                        check(
                            cuMemcpyHtoDAsync_v2(
                                dst.ptr + (d_base + off) as u64,
                                stg[slot].ptr as *const c_void,
                                n,
                                self.stream,
                            ),
                            "cuMemcpyHtoDAsync(strided_staged)",
                        );
                    }
                    ev[slot].record(self);
                    in_flight[slot] = true;
                    slot ^= 1;
                    off += n;
                }
            }
            self.sync();
        }

        /// Zero-memcpy strided direct-DMA upload from a CUDA pinned host buffer straight
        /// into VRAM (`n_rows` async H2D transfers at full PCIe Gen4 wire bandwidth).
        #[allow(clippy::too_many_arguments)]
        pub fn upload_strided_from_pinned(
            &self,
            dst: &Buf,
            dst_row_bytes: usize,
            dst_col_off: usize,
            src: &PinnedBuf,
            src_row_bytes: usize,
            src_col_off: usize,
            copy_bytes: usize,
            n_rows: usize,
        ) {
            self.upload_strided_from_pinned_at(
                dst,
                0,
                dst_row_bytes,
                dst_col_off,
                src,
                src_row_bytes,
                src_col_off,
                copy_bytes,
                n_rows,
            );
        }

        #[allow(clippy::too_many_arguments)]
        pub fn upload_strided_from_pinned_at(
            &self,
            dst: &Buf,
            dst_base_off: usize,
            dst_row_bytes: usize,
            dst_col_off: usize,
            src: &PinnedBuf,
            src_row_bytes: usize,
            src_col_off: usize,
            copy_bytes: usize,
            n_rows: usize,
        ) {
            if n_rows == 0 || copy_bytes == 0 {
                return;
            }
            assert!(
                src_col_off + copy_bytes <= src_row_bytes
                    && n_rows * src_row_bytes <= src.len,
                "upload_strided_from_pinned src out of bounds"
            );
            assert!(
                dst_col_off + copy_bytes <= dst_row_bytes
                    && dst_base_off + n_rows * dst_row_bytes <= dst.len,
                "upload_strided_from_pinned dst out of bounds"
            );
            for r in 0..n_rows {
                let s_off = r * src_row_bytes + src_col_off;
                let d_off = dst_base_off + r * dst_row_bytes + dst_col_off;
                unsafe {
                    check(
                        cuMemcpyHtoDAsync_v2(
                            dst.ptr + d_off as u64,
                            src.ptr.add(s_off) as *const c_void,
                            copy_bytes,
                            self.stream,
                        ),
                        "cuMemcpyHtoDAsync(strided_pinned)",
                    );
                }
            }
            self.sync();
        }

        /// Stream-ordered device-to-host copy (waits for prior kernels on `self.stream`).
        pub fn download_at(&self, src: &Buf, src_off: usize, dst: &mut [u8]) {
            assert!(
                src_off.checked_add(dst.len()).is_some_and(|end| end <= src.len),
                "download_at out of bounds: src_off={src_off} len={} src.len={}",
                dst.len(),
                src.len
            );
            if dst.is_empty() {
                return;
            }
            unsafe {
                check(
                    cuMemcpyDtoHAsync_v2(
                        dst.as_mut_ptr() as *mut c_void,
                        src.ptr + src_off as u64,
                        dst.len(),
                        self.stream,
                    ),
                    "cuMemcpyDtoHAsync(at)",
                );
            }
            self.sync();
        }

        pub fn download_at_async(&self, src: &Buf, src_off: usize, dst: &mut PinnedBuf, len: usize) {
            assert!(
                len <= dst.len && src_off.checked_add(len).is_some_and(|end| end <= src.len),
                "download_at_async out of bounds: src_off={src_off} len={len} src.len={} dst.len={}",
                src.len,
                dst.len
            );
            if len == 0 {
                return;
            }
            unsafe {
                check(
                    cuMemcpyDtoHAsync_v2(
                        dst.ptr as *mut c_void,
                        src.ptr + src_off as u64,
                        len,
                        self.stream,
                    ),
                    "cuMemcpyDtoHAsync",
                );
            }
        }

        pub fn copy_d2d_async(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, len: usize) {
            assert!(
                src_off.checked_add(len).is_some_and(|end| end <= src.len)
                    && dst_off.checked_add(len).is_some_and(|end| end <= dst.len),
                "copy_d2d_async out of bounds: src_off={src_off} dst_off={dst_off} len={len} src.len={} dst.len={}",
                src.len,
                dst.len
            );
            if len == 0 {
                return;
            }
            unsafe {
                check(
                    cuMemcpyDtoDAsync_v2(
                        dst.ptr + dst_off as u64,
                        src.ptr + src_off as u64,
                        len,
                        self.stream,
                    ),
                    "cuMemcpyDtoDAsync",
                );
            }
        }

        pub fn zero_async(&self, dst: &Buf) {
            unsafe {
                check(cuMemsetD8Async(dst.ptr, 0, dst.len, self.stream), "cuMemsetD8Async");
            }
        }

        pub fn memset_u8_range_async(&self, dst: &Buf, off: usize, len: usize, val: u8) {
            assert!(
                off.checked_add(len).is_some_and(|end| end <= dst.len),
                "memset_u8_range_async out of bounds: off={off} len={len} dst.len={}",
                dst.len
            );
            if len == 0 {
                return;
            }
            unsafe {
                check(
                    cuMemsetD8Async(dst.ptr + off as u64, val, len, self.stream),
                    "cuMemsetD8Async(range)",
                );
            }
        }

        #[inline]
        pub fn launch<T>(
            &self,
            name: &str,
            ptrs: &DevPtrs,
            args: &T,
            grid: (usize, usize, usize),
            block: usize,
        ) {
            if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
                return;
            }
            let f = self.func(name);
            let mut p0 = ptrs as *const DevPtrs as *mut c_void;
            let mut p1 = args as *const T as *mut c_void;
            let mut params: [*mut c_void; 2] = [p0, p1];
            unsafe {
                check(
                    cuLaunchKernel(
                        f,
                        grid.0 as c_uint,
                        grid.1 as c_uint,
                        grid.2 as c_uint,
                        block as c_uint,
                        1,
                        1,
                        0,
                        self.stream,
                        params.as_mut_ptr(),
                        ptr::null_mut(),
                    ),
                    name,
                );
            }
            let _ = (&mut p0, &mut p1);
        }

        pub fn sync(&self) {
            unsafe { check(cuStreamSynchronize(self.stream), "cuStreamSynchronize") };
        }

        /// Capture a sequence of kernel launches into an executable CUDA Graph.
        /// Note: captured graphs bake device buffer pointers; callers must invalidate
        /// and re-capture whenever KV or activation buffers are reallocated.
        pub fn capture_graph(&self, record: impl FnOnce()) -> CudaGraph {
            unsafe {
                check(
                    cuStreamBeginCapture_v2(self.stream, CU_STREAM_CAPTURE_MODE_RELAXED),
                    "cuStreamBeginCapture",
                );
            }
            record();
            let mut graph: CUgraph = ptr::null_mut();
            let mut exec: CUgraphExec = ptr::null_mut();
            unsafe {
                check(cuStreamEndCapture(self.stream, &mut graph), "cuStreamEndCapture");
                check(
                    cuGraphInstantiateWithFlags(&mut exec, graph, 0),
                    "cuGraphInstantiate",
                );
            }
            CudaGraph { graph, exec }
        }
    }

    impl Drop for Gpu {
        fn drop(&mut self) {
            unsafe {
                let _ = cuStreamSynchronize(self.stream);
                if self.ballast_ptr != 0 {
                    let _ = cuMemFree_v2(self.ballast_ptr);
                    BALLAST_BYTES.store(0, Ordering::Relaxed);
                }
                let _ = cuStreamDestroy_v2(self.stream);
                let _ = cuModuleUnload(self.module);
                let _ = cuCtxDestroy_v2(self.ctx);
            }
        }
    }
}

// =============================================================================
// Compile-time stub backend (for macOS / non-CUDA host checking & unit tests)
// =============================================================================
#[cfg(not(cuda_enabled))]
#[allow(dead_code)]
mod imp {
    use super::{get_vram_cap_mib, DevPtrs, DeviceInfo, VramAccounting};

    pub struct Buf {
        pub ptr: u64,
        pub len: usize,
    }
    impl Buf {
        pub fn len(&self) -> usize {
            self.len
        }
    }

    pub struct PinnedBuf {
        pub dev_ptr: u64,
        data: Vec<u8>,
    }
    impl PinnedBuf {
        pub fn len(&self) -> usize {
            self.data.len()
        }
        pub fn as_slice(&self) -> &[u8] {
            &self.data
        }
        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            &mut self.data
        }
    }

    pub struct RegisteredHostBuf {
        pub dev_ptr: u64,
        data: Vec<u8>,
    }
    impl RegisteredHostBuf {
        pub fn len(&self) -> usize {
            self.data.len()
        }
        pub fn as_slice(&self) -> &[u8] {
            &self.data
        }
    }

    pub struct Event;
    impl Event {
        pub fn new() -> Self {
            Event
        }
        pub fn record(&self, _gpu: &Gpu) {}
        pub fn sync(&self) {}
        pub fn elapsed_ms(&self, _start: &Event) -> f64 {
            0.0
        }
    }

    pub struct CudaGraph;
    impl CudaGraph {
        pub fn launch(&self, _gpu: &Gpu) {
            panic!("CUDA backend not compiled (build on Linux with nvcc)");
        }
    }

    pub struct Gpu {
        pub info: DeviceInfo,
    }

    impl Gpu {
        pub fn probe_device(_ordinal: i32) -> DeviceInfo {
            panic!("CUDA backend not compiled: run `cargo build --release` on an NVIDIA GPU EC2 instance with nvcc installed");
        }
        pub fn new(_fatbin: &[u8], _kernels: &[&str]) -> Gpu {
            panic!("CUDA backend not compiled: run `cargo build --release` on an NVIDIA GPU EC2 instance with nvcc installed");
        }
        pub fn preload(&self, _kernels: &[&str]) {}
        pub fn free_vram(&self) -> (usize, usize) {
            (0, 0)
        }
        pub fn vram_accounting(&self) -> VramAccounting {
            VramAccounting {
                cap_mib: get_vram_cap_mib(),
                ..Default::default()
            }
        }
        pub fn buffer(&self, len: usize) -> Buf {
            Buf { ptr: 0, len }
        }
        pub fn buffer_zeroed(&self, len: usize) -> Buf {
            Buf { ptr: 0, len }
        }
        pub fn buffer_with(&self, data: &[u8]) -> Buf {
            Buf {
                ptr: 0,
                len: data.len(),
            }
        }
        pub fn buffer_streamed_fd(
            &self,
            _fd: std::os::unix::io::RawFd,
            len: usize,
            _drop_page_cache: bool,
        ) -> Buf {
            Buf { ptr: 0, len }
        }
        pub fn buffer_streamed_spans_fd(
            &self,
            _fd: std::os::unix::io::RawFd,
            _spans: &[(u64, u64, u64)],
            total_bytes: usize,
            _drop_page_cache: bool,
        ) -> Buf {
            Buf {
                ptr: 0,
                len: total_bytes,
            }
        }
        pub fn buffer_streamed(&self, data: &[u8]) -> Buf {
            Buf {
                ptr: 0,
                len: data.len(),
            }
        }
        pub fn pinned(&self, len: usize) -> PinnedBuf {
            PinnedBuf { dev_ptr: 0, data: vec![0; len] }
        }
        pub fn register_host_vec(&self, data: Vec<u8>) -> RegisteredHostBuf {
            RegisteredHostBuf { dev_ptr: 0, data }
        }
        pub fn upload_at(&self, dst: &Buf, dst_off: usize, src: &[u8]) {
            assert!(
                dst_off.checked_add(src.len()).is_some_and(|end| end <= dst.len),
                "upload_at out of bounds: dst_off={dst_off} len={} dst.len={}",
                src.len(),
                dst.len
            );
        }
        #[allow(clippy::too_many_arguments)]
        pub fn upload_strided_staged_pinned(
            &self,
            dst: &Buf,
            dst_row_bytes: usize,
            dst_col_off: usize,
            src: &[u8],
            src_row_bytes: usize,
            src_col_off: usize,
            copy_bytes: usize,
            n_rows: usize,
            _stg: &mut [PinnedBuf; 2],
        ) {
            if n_rows == 0 || copy_bytes == 0 {
                return;
            }
            assert!(src_col_off + copy_bytes <= src_row_bytes && n_rows * src_row_bytes <= src.len());
            assert!(dst_col_off + copy_bytes <= dst_row_bytes && n_rows * dst_row_bytes <= dst.len);
        }
        #[allow(clippy::too_many_arguments)]
        pub fn upload_strided_from_pinned(
            &self,
            dst: &Buf,
            dst_row_bytes: usize,
            dst_col_off: usize,
            src: &PinnedBuf,
            src_row_bytes: usize,
            src_col_off: usize,
            copy_bytes: usize,
            n_rows: usize,
        ) {
            self.upload_strided_from_pinned_at(
                dst,
                0,
                dst_row_bytes,
                dst_col_off,
                src,
                src_row_bytes,
                src_col_off,
                copy_bytes,
                n_rows,
            );
        }
        #[allow(clippy::too_many_arguments)]
        pub fn upload_strided_from_pinned_at(
            &self,
            dst: &Buf,
            dst_base_off: usize,
            dst_row_bytes: usize,
            dst_col_off: usize,
            src: &PinnedBuf,
            src_row_bytes: usize,
            src_col_off: usize,
            copy_bytes: usize,
            n_rows: usize,
        ) {
            if n_rows == 0 || copy_bytes == 0 {
                return;
            }
            assert!(src_col_off + copy_bytes <= src_row_bytes && n_rows * src_row_bytes <= src.data.len());
            assert!(
                dst_col_off + copy_bytes <= dst_row_bytes
                    && dst_base_off + n_rows * dst_row_bytes <= dst.len
            );
        }
        pub fn download_at(&self, src: &Buf, src_off: usize, dst: &mut [u8]) {
            assert!(
                src_off.checked_add(dst.len()).is_some_and(|end| end <= src.len),
                "download_at out of bounds: src_off={src_off} len={} src.len={}",
                dst.len(),
                src.len
            );
        }
        pub fn download_at_async(&self, src: &Buf, src_off: usize, dst: &mut PinnedBuf, len: usize) {
            assert!(
                len <= dst.data.len() && src_off.checked_add(len).is_some_and(|end| end <= src.len),
                "download_at_async out of bounds: src_off={src_off} len={len} src.len={} dst.len={}",
                src.len,
                dst.data.len()
            );
        }
        pub fn copy_d2d_async(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, len: usize) {
            assert!(
                src_off.checked_add(len).is_some_and(|end| end <= src.len)
                    && dst_off.checked_add(len).is_some_and(|end| end <= dst.len),
                "copy_d2d_async out of bounds: src_off={src_off} dst_off={dst_off} len={len} src.len={} dst.len={}",
                src.len,
                dst.len
            );
        }
        pub fn zero_async(&self, _dst: &Buf) {}
        pub fn memset_u8_range_async(&self, dst: &Buf, off: usize, len: usize, _val: u8) {
            assert!(
                off.checked_add(len).is_some_and(|end| end <= dst.len),
                "memset_u8_range_async out of bounds: off={off} len={len} dst.len={}",
                dst.len
            );
        }
        pub fn launch<T>(&self, _name: &str, _ptrs: &DevPtrs, _args: &T, _grid: (usize, usize, usize), _block: usize) {}
        pub fn sync(&self) {}
        pub fn capture_graph(&self, _record: impl FnOnce()) -> CudaGraph {
            CudaGraph
        }
    }
}

#[allow(unused_imports)]
pub use imp::{Buf, CudaGraph, Event, Gpu, PinnedBuf, RegisteredHostBuf};
