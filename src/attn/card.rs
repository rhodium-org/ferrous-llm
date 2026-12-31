//! The kernels of `kernels/attn_shared.cu` and the memory they work in.

use std::ffi::c_void;

use super::blocks::W;
use super::read::Entry;
use crate::cuda::{CuDevicePtr, CuFunction, CuModule, CudaContext, GpuBuf, PinnedBuf};

#[cfg(not(ferrous_no_cuda))]
const PTX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/attn_shared.ptx"));
#[cfg(ferrous_no_cuda)]
const PTX: &[u8] = &[];

/// warps of a thread block, as in the kernel
const WARPS: usize = 8;
/// strands that `attn_shared_merge` has room for
const MAX_STRANDS: usize = 1024;

/// The numbers of a model that matter here.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub max_seq: usize,
    pub max_batch: usize,
}

impl Shape {
    /// query heads that share a key head
    pub fn group(&self) -> usize {
        self.n_heads / self.n_kv
    }

    /// `None` if there are kernels for it, otherwise the reason why not
    pub fn refused(&self) -> Option<&'static str> {
        if self.n_kv == 0 || self.n_heads % self.n_kv != 0 || self.group() > 8 {
            Some("more than 8 query heads share a key head, or they do not share evenly")
        } else if self.head_dim != 64 && self.head_dim != 128 {
            Some("the heads have neither 64 nor 128 values")
        } else {
            None
        }
    }
}

/// Which part of the past a launch reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lists {
    /// everything
    All,
    /// every key head has a list of its own, and the kernel reports how much attention each block got
    PerHead,
    /// one list for the layer
    PerLayer,
}

/// One layer's attention for `batch` tokens from `start_pos` on, or from the position at the address `d_pos`.
pub struct Job {
    pub layer: usize,
    pub q: CuDevicePtr,
    pub k: CuDevicePtr,
    pub v: CuDevicePtr,
    pub out: CuDevicePtr,
    pub out_q8: CuDevicePtr,
    pub start_pos: usize,
    pub d_pos: CuDevicePtr,
    pub batch: usize,
    pub scale: f32,
    pub lists: Lists,
}

pub struct Card {
    fn_part: CuFunction,
    fn_merge: CuFunction,
    fn_report: CuFunction,
    _module: CuModule,
    pub shape: Shape,
    units: usize,
    meta: GpuBuf,
    part: GpuBuf,
    /// [layer][query head] largest score and one over the sum of the weights, of the last token
    total: GpuBuf,
    offs: GpuBuf,
    entries: GpuBuf,
    mass: GpuBuf,
    shares: GpuBuf,
    h_offs: PinnedBuf,
    h_entries: PinnedBuf,
    h_shares: PinnedBuf,
}

macro_rules! args {
    ($($x:expr),* $(,)?) => { [$(&$x as *const _ as *mut c_void),*] };
}

impl Card {
    pub fn new(ctx: &CudaContext, shape: Shape) -> Result<Self, String> {
        if let Some(why) = shape.refused() {
            return Err(format!("no kernels for shared reads: {why}"));
        }
        let mut text = PTX.to_vec();
        text.push(0);
        let module = ctx.load_ptx(&text)?;
        let units = (ctx.sm_count.max(1)) as usize;
        let (heads, group) = (shape.n_heads, shape.group());
        // strands of all tokens of a batch
        let strands = (1..=shape.max_batch.max(1)).map(|b| b * Self::cut(units, shape.n_kv, b).1).max().unwrap_or(1);
        let lists = shape.n_layers * shape.n_kv;
        let entries = lists * (shape.max_seq / W + 2);
        Ok(Self {
            fn_part: ctx.get_fn(module, &format!("attn_shared_part_g{group}_d{}", shape.head_dim))?,
            fn_merge: ctx.get_fn(module, "attn_shared_merge")?,
            fn_report: ctx.get_fn(module, "attn_shared_report")?,
            _module: module,
            shape,
            units,
            meta: GpuBuf::alloc(ctx, strands * heads * 8)?,
            part: GpuBuf::alloc(ctx, strands * heads * shape.head_dim * 4)?,
            total: GpuBuf::alloc(ctx, shape.n_layers * heads * 8)?,
            offs: GpuBuf::alloc(ctx, (lists + 1) * 4)?,
            entries: GpuBuf::alloc(ctx, entries * size_of::<Entry>())?,
            mass: GpuBuf::alloc(ctx, entries * group * 8)?,
            shares: GpuBuf::alloc(ctx, entries * 4)?,
            h_offs: PinnedBuf::alloc(ctx, (lists + 1) * 4)?,
            h_entries: PinnedBuf::alloc(ctx, entries * size_of::<Entry>())?,
            h_shares: PinnedBuf::alloc(ctx, entries * 4)?,
        })
    }

    pub fn free(&mut self, ctx: &CudaContext) {
        for b in [&mut self.meta, &mut self.part, &mut self.total, &mut self.offs, &mut self.entries, &mut self.mass, &mut self.shares] {
            b.free_with(ctx);
        }
        for b in [&mut self.h_offs, &mut self.h_entries, &mut self.h_shares] {
            b.free_with(ctx);
        }
    }

    /// Thread blocks per key head (and per 8 tokens of a batch), and strands per query head and token: about two thread blocks for every unit of the card.
    fn cut(units: usize, n_kv: usize, batch: usize) -> (usize, usize) {
        if batch == 1 {
            let blocks = (2 * units).div_ceil(n_kv).min(MAX_STRANDS / WARPS);
            (blocks, blocks * WARPS)
        } else {
            let blocks = (2 * units / (n_kv * batch.div_ceil(WARPS))).clamp(1, MAX_STRANDS);
            (blocks, blocks)
        }
    }

    // tl: implements ferrous-fork/REQ-0004
    pub fn launch(&self, ctx: &CudaContext, j: &Job) -> Result<(), String> {
        let s = &self.shape;
        if j.batch == 0 || j.batch > s.max_batch || j.layer >= s.n_layers {
            return Err(format!("shared reads: a batch of {} in layer {} was not planned for", j.batch, j.layer));
        }
        let (blocks, strands) = Self::cut(self.units, s.n_kv, j.batch);
        let by_token = (j.batch > 1) as i32;
        let (offs, entries, mass) = match j.lists {
            Lists::All => (0, 0, 0),
            Lists::PerHead => (self.offs.ptr, self.entries.ptr, self.mass.ptr),
            Lists::PerLayer => (self.offs.ptr, self.entries.ptr, 0),
        };
        let per_head = (j.lists == Lists::PerHead) as i32;
        let list = (if j.lists == Lists::PerHead { j.layer * s.n_kv } else { j.layer }) as i32;
        let (n_kv, start, batch, n_strands) = (s.n_kv as i32, j.start_pos as i32, j.batch as i32, strands as i32);
        let total = self.total.ptr + (j.layer * s.n_heads * 8) as u64;
        let (n_q, head_dim) = (s.n_heads as i32, s.head_dim as i32);
        ctx.launch(
            self.fn_part,
            (blocks as u32, s.n_kv as u32, if by_token == 1 { j.batch.div_ceil(WARPS) as u32 } else { 1 }),
            (32 * WARPS as u32, 1, 1),
            0,
            ctx.compute_stream,
            &mut args![j.q, j.k, j.v, offs, entries, mass, self.meta.ptr, self.part.ptr, n_kv, start, j.d_pos, batch, by_token, list, per_head, j.scale],
        )?;
        ctx.launch(
            self.fn_merge,
            (s.n_heads as u32, j.batch as u32, 1),
            (128, 1, 1),
            0,
            ctx.compute_stream,
            &mut args![self.meta.ptr, self.part.ptr, total, j.out, j.out_q8, n_q, head_dim, n_strands],
        )
    }

    /// After the last layer of a token with lists per head: how much attention every block got.
    pub fn launch_report(&self, ctx: &CudaContext) -> Result<(), String> {
        let (lists, group) = (self.shape.n_layers * self.shape.n_kv, self.shape.group() as i32);
        ctx.launch(
            self.fn_report,
            (lists as u32, 1, 1),
            (128, 1, 1),
            0,
            ctx.compute_stream,
            &mut args![self.offs.ptr, self.mass.ptr, self.total.ptr, self.shares.ptr, group],
        )
    }

    /// Room for the lists of the next launch: where each one starts, and all of them one behind the other.
    pub fn lists(&mut self) -> (&mut [u32], &mut [Entry]) {
        unsafe {
            (
                std::slice::from_raw_parts_mut(self.h_offs.ptr.cast(), self.h_offs.len / 4),
                std::slice::from_raw_parts_mut(self.h_entries.ptr.cast(), self.h_entries.len / size_of::<Entry>()),
            )
        }
    }

    /// Sends the lists to the card. They must not be touched until the stream was waited for.
    pub fn send_lists(&self, ctx: &CudaContext, n_lists: usize, n_entries: usize) -> Result<(), String> {
        ctx.h2d_async(self.offs.ptr, self.h_offs.ptr, (n_lists + 1) * 4, ctx.compute_stream)?;
        ctx.h2d_async(self.entries.ptr, self.h_entries.ptr, n_entries * size_of::<Entry>(), ctx.compute_stream)
    }

    /// Asks for the report. It is there once the stream was waited for.
    pub fn fetch_shares(&self, ctx: &CudaContext, n_entries: usize) -> Result<(), String> {
        ctx.d2h_async(self.h_shares.ptr, self.shares.ptr, n_entries * 4, ctx.compute_stream)
    }

    pub fn shares(&self) -> &[f32] {
        self.h_shares.as_f32_slice()
    }
}
