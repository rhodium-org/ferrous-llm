//! `--backend cpu`: a dense model on a machine without an NVIDIA card. Not in the original project.
//!
//! The engine reaches the card only through the table of driver functions in `CudaApi`. Here is a table whose card memory is ordinary memory, so loading
//! and copying work as they are. It cannot run a kernel. With every layer on the processor the card was only asked for the end of a pass, that is the last
//! norm, the output head and the likeliest word, and that is computed here.
// tl: implements ferrous-fork/REQ-0028

use std::alloc::{Layout, alloc, dealloc};
use std::ffi::{c_char, c_int, c_uint, c_void};
use std::ptr;
use std::sync::atomic::AtomicUsize;

use crate::cuda::{CuDevicePtr, CuFunction, CuModule, CuResult, CuStream, CudaApi, CudaContext, GpuBuf};
use crate::gguf::GgufFile;
use crate::model::{GpuWeight, ModelConfig, ScratchBuffers};
use crate::profiler::get_system_ram_bytes;
use crate::quant::{CpuPool, CpuQ8Block, quantize_f32_to_cpu_q8, vec_dot_quant_multi_dispatched};

/// the number of a card that is not there
const NO_CARD: c_int = -1;
/// what a kernel or a recording answers: CUDA's number for "not supported"
const NOT_SUPPORTED: CuResult = 801;
const OUT_OF_MEMORY: CuResult = 2;
/// in front of every allocation, for its size
const FRONT: usize = 64;

unsafe fn take(bytes: usize) -> *mut u8 {
    let Ok(layout) = Layout::from_size_align(bytes + FRONT, FRONT) else { return ptr::null_mut() };
    unsafe {
        let p = alloc(layout);
        if p.is_null() {
            return p;
        }
        (p as *mut usize).write(bytes);
        p.add(FRONT)
    }
}

unsafe fn give_back(p: *mut u8) {
    if !p.is_null() {
        unsafe {
            let front = p.sub(FRONT);
            dealloc(front, Layout::from_size_align_unchecked((front as *const usize).read() + FRONT, FRONT));
        }
    }
}

unsafe extern "system" fn alloc_card(out: *mut CuDevicePtr, bytes: usize) -> CuResult {
    unsafe {
        *out = take(bytes) as CuDevicePtr;
        if *out == 0 { OUT_OF_MEMORY } else { 0 }
    }
}
unsafe extern "system" fn free_card(p: CuDevicePtr) -> CuResult {
    unsafe { give_back(p as *mut u8) };
    0
}
unsafe extern "system" fn alloc_host(out: *mut *mut c_void, bytes: usize) -> CuResult {
    unsafe {
        *out = take(bytes) as *mut c_void;
        if (*out).is_null() { OUT_OF_MEMORY } else { 0 }
    }
}
unsafe extern "system" fn alloc_host_flags(out: *mut *mut c_void, bytes: usize, _: c_uint) -> CuResult {
    unsafe { alloc_host(out, bytes) }
}
unsafe extern "system" fn free_host(p: *mut c_void) -> CuResult {
    unsafe { give_back(p as *mut u8) };
    0
}
unsafe extern "system" fn same_address(out: *mut CuDevicePtr, p: *mut c_void, _: c_uint) -> CuResult {
    unsafe { *out = p as CuDevicePtr };
    0
}
unsafe extern "system" fn memory(free: *mut usize, total: *mut usize) -> CuResult {
    let (f, t) = get_system_ram_bytes();
    unsafe { (*free, *total) = (f as usize, t as usize) };
    0
}
unsafe extern "system" fn to_card(dst: CuDevicePtr, src: *const c_void, n: usize) -> CuResult {
    unsafe { ptr::copy(src as *const u8, dst as *mut u8, n) };
    0
}
unsafe extern "system" fn from_card(dst: *mut c_void, src: CuDevicePtr, n: usize) -> CuResult {
    unsafe { ptr::copy(src as *const u8, dst as *mut u8, n) };
    0
}
unsafe extern "system" fn within_card(dst: CuDevicePtr, src: CuDevicePtr, n: usize) -> CuResult {
    unsafe { ptr::copy(src as *const u8, dst as *mut u8, n) };
    0
}
unsafe extern "system" fn to_card_later(dst: CuDevicePtr, src: *const c_void, n: usize, _: CuStream) -> CuResult {
    unsafe { to_card(dst, src, n) }
}
unsafe extern "system" fn from_card_later(dst: *mut c_void, src: CuDevicePtr, n: usize, _: CuStream) -> CuResult {
    unsafe { from_card(dst, src, n) }
}
unsafe extern "system" fn within_card_later(dst: CuDevicePtr, src: CuDevicePtr, n: usize, _: CuStream) -> CuResult {
    unsafe { within_card(dst, src, n) }
}
unsafe extern "system" fn fill(dst: CuDevicePtr, x: u8, n: usize, _: CuStream) -> CuResult {
    unsafe { ptr::write_bytes(dst as *mut u8, x, n) };
    0
}
// the kernels are asked for when the engine starts, so they have to be there; starting one is refused
unsafe extern "system" fn module(out: *mut CuModule, _: *const c_void, _: c_uint, _: *mut c_int, _: *mut *mut c_void) -> CuResult {
    unsafe { *out = ptr::dangling_mut::<u8>() as CuModule };
    0
}
unsafe extern "system" fn function(out: *mut CuFunction, _: CuModule, _: *const c_char) -> CuResult {
    unsafe { *out = ptr::dangling_mut::<u8>() as CuFunction };
    0
}

/// a driver function that has nothing to do here and answers with a fixed number
macro_rules! answers {
    ($code:expr; $($t:ty),*) => {{
        unsafe extern "system" fn f($(_: $t),*) -> CuResult {
            $code
        }
        f
    }};
}

#[rustfmt::skip]
fn api() -> CudaApi {
    type P = *mut c_void;
    CudaApi {
        cuInit: answers!(0; c_uint),
        cuDeviceGetCount: answers!(0; *mut c_int),
        cuDeviceGet: answers!(0; *mut c_int, c_int),
        cuDeviceGetName: answers!(0; *mut c_char, c_int, c_int),
        cuDeviceTotalMem_v2: answers!(0; *mut usize, c_int),
        cuDeviceGetAttribute: answers!(0; *mut c_int, c_int, c_int),
        cuCtxCreate_v2: answers!(0; *mut P, c_uint, c_int),
        cuCtxSetCurrent: answers!(0; P),
        cuCtxSynchronize: answers!(0; ),
        cuMemGetInfo_v2: memory,
        cuMemAlloc_v2: alloc_card,
        cuMemFree_v2: free_card,
        cuMemAllocHost_v2: alloc_host,
        cuMemHostAlloc: alloc_host_flags,
        cuMemHostGetDevicePointer_v2: same_address,
        cuMemFreeHost: free_host,
        cuMemcpyHtoD_v2: to_card,
        cuMemcpyDtoH_v2: from_card,
        cuMemcpyDtoD_v2: within_card,
        cuMemcpyDtoDAsync_v2: within_card_later,
        cuMemcpyHtoDAsync_v2: to_card_later,
        cuMemcpyDtoHAsync_v2: from_card_later,
        cuMemsetD8Async: fill,
        cuStreamCreate: answers!(0; *mut P, c_uint),
        cuStreamDestroy_v2: answers!(0; P),
        cuStreamSynchronize: answers!(0; P),
        cuStreamQuery: answers!(0; P),
        cuEventCreate: answers!(0; *mut P, c_uint),
        cuEventDestroy_v2: answers!(0; P),
        cuEventRecord: answers!(0; P, P),
        cuEventSynchronize: answers!(0; P),
        cuEventElapsedTime: answers!(0; *mut f32, P, P),
        cuModuleLoadDataEx: module,
        cuModuleUnload: answers!(0; P),
        cuModuleGetFunction: function,
        cuStreamBeginCapture_v2: answers!(NOT_SUPPORTED; P, c_uint),
        cuStreamEndCapture: answers!(NOT_SUPPORTED; P, *mut P),
        cuGraphInstantiateWithFlags: answers!(NOT_SUPPORTED; *mut P, P, u64),
        cuGraphLaunch: answers!(NOT_SUPPORTED; P, P),
        cuGraphDestroy: answers!(0; P),
        cuGraphExecDestroy: answers!(0; P),
        cuLaunchKernel: answers!(NOT_SUPPORTED; P, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, P, *mut P, *mut P),
    }
}

impl CudaContext {
    /// Takes the place of a card: its memory is ordinary memory, and it runs no kernels.
    pub fn without_card() -> Self {
        Self {
            api: api(),
            device: NO_CARD,
            ctx: ptr::null_mut(),
            device_name: "none, everything on the processor".into(),
            total_vram: 0,
            sm_count: 0,
            compute_stream: ptr::null_mut(),
            copy_stream: ptr::null_mut(),
            allocated_vram: AtomicUsize::new(0),
            peak_vram: AtomicUsize::new(0),
        }
    }

    pub fn has_card(&self) -> bool {
        self.device != NO_CARD
    }
}

/// What keeps a model from running without a card.
pub fn refuses(gguf: &GgufFile, cfg: &ModelConfig, cpu_only: bool) -> Result<(), String> {
    let why = if cfg.n_experts > 0 {
        "models with experts keep their attention on the card"
    } else if gguf.tensors.keys().any(|k| k.contains(".shortconv.")) {
        "short convolutions are only computed on the card"
    } else if !cpu_only {
        "the layers have to stay with the processor, --cpu-only"
    } else {
        return Ok(());
    };
    Err(format!("--backend cpu: {why}"))
}

/// The end of a pass for the tokens in `x`, which is what the last layer left: the last norm, the output head, and the likeliest word. The logits and
/// the words end up where the card would have put them. The sums are the same as there, up to rounding.
pub fn last_step(pool: &CpuPool, cfg: &ModelConfig, norm: &GpuBuf, head: &GpuWeight, x: &mut [f32], q8: &mut [Vec<CpuQ8Block>], out: &mut ScratchBuffers) {
    let (dim, words, n, row) = (cfg.dim, cfg.vocab_size, x.len() / cfg.dim, head.ty.row_bytes(cfg.dim));
    // without a card both are in ordinary memory
    let norm = unsafe { std::slice::from_raw_parts(norm.ptr as *const f32, dim) };
    let head_rows = unsafe { std::slice::from_raw_parts(head.buf.ptr as *const u8, words * row) };
    for (x, q) in x.chunks_exact_mut(dim).zip(q8.iter_mut()) {
        let scale = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / dim as f32 + cfg.rms_eps).sqrt();
        x.iter_mut().zip(norm).for_each(|(v, w)| *v *= scale * w);
        quantize_f32_to_cpu_q8(x, q);
    }
    let xs: Vec<&[f32]> = x.chunks_exact(dim).collect();
    let qs: Vec<&[CpuQ8Block]> = q8[..n].iter().map(Vec::as_slice).collect();
    let logits = &mut out.h_logits.as_f32_mut_slice()[..n * words];
    let to = logits.as_mut_ptr() as usize;
    pool.parallel_for(|t, threads| {
        let mut sums = vec![0.0f32; n];
        for r in words * t / threads..words * (t + 1) / threads {
            vec_dot_quant_multi_dispatched(pool.has_vnni, head.ty, &head_rows[r * row..(r + 1) * row], &xs, &qs, &mut sums);
            for (i, &s) in sums.iter().enumerate() {
                let s = if cfg.final_logit_softcap > 0.0 { cfg.final_logit_softcap * (s / cfg.final_logit_softcap).tanh() } else { s };
                // every word belongs to one thread
                unsafe { (to as *mut f32).add(i * words + r).write(s) };
            }
        }
    });
    let best = out.h_argmax.ptr as *mut i32;
    for (i, l) in logits.chunks_exact(words).enumerate() {
        let top = l.iter().enumerate().fold((0, f32::NEG_INFINITY), |a, (w, &v)| if v > a.1 { (w, v) } else { a }).0;
        unsafe { best.add(i).write(top as i32) };
    }
}
