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
/// parts of a head that `attn_shared_merge` has room for
const MAX_PARTS: usize = 256;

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
}

pub struct Card {
    fn_token: CuFunction,
    fn_text: CuFunction,
    fn_merge: CuFunction,
    fn_report: CuFunction,
    _module: CuModule,
    pub shape: Shape,
    units: usize,
    meta: GpuBuf,
    part: GpuBuf,
    /// [layer][query head] largest score and one over the sum of the weights, of the last token
    total: GpuBuf,
    lists: Option<Room>,
}

/// Memory for lists of blocks and the report about them, on the card and for the way there and back. It grows with the longest chat, and reading
/// everything does without it.
struct Room {
    offs: GpuBuf,
    entries: GpuBuf,
    mass: GpuBuf,
    shares: GpuBuf,
    h_offs: PinnedBuf,
    h_entries: PinnedBuf,
    h_shares: PinnedBuf,
}

/// The text of the kernels with the wanted ones only. For the first start the driver has to translate them, which takes seconds for all shapes of models,
/// and a model needs those for its own.
fn only(ptx: &str, wanted: &[&str]) -> String {
    const ENTRY: &str = "\n.visible .entry ";
    let mut kernels = ptx.split(ENTRY);
    let mut text = kernels.next().unwrap_or_default().to_string();
    for k in kernels.filter(|k| wanted.iter().any(|w| k.strip_prefix(w).is_some_and(|k| k.starts_with('(')))) {
        text.push_str(ENTRY);
        text.push_str(k);
    }
    text
}

macro_rules! args {
    ($($x:expr),* $(,)?) => { [$(&$x as *const _ as *mut c_void),*] };
}

impl Card {
    pub fn new(ctx: &CudaContext, shape: Shape) -> Result<Self, String> {
        if let Some(why) = shape.refused() {
            return Err(format!("no kernels for shared reads: {why}"));
        }
        let group = shape.group();
        let (token, text) = (format!("attn_shared_token_g{group}_d{}", shape.head_dim), format!("attn_shared_text_g{group}_d{}", shape.head_dim));
        let (merge, report) = ("attn_shared_merge", "attn_shared_report");
        let mut ptx = only(&String::from_utf8_lossy(PTX), &[&token, &text, merge, report]);
        ptx.push('\0');
        let module = ctx.load_ptx(ptx.as_bytes())?;
        let (units, heads) = (ctx.sm_count.max(1) as usize, shape.n_heads);
        // parts of all tokens of a batch
        let parts = (1..=shape.max_batch.max(1)).map(|b| b * Self::cut(units, shape.n_kv, b)).max().unwrap_or(1);
        Ok(Self {
            fn_token: ctx.get_fn(module, &token)?,
            fn_text: ctx.get_fn(module, &text)?,
            fn_merge: ctx.get_fn(module, merge)?,
            fn_report: ctx.get_fn(module, report)?,
            _module: module,
            shape,
            units,
            meta: GpuBuf::alloc(ctx, parts * heads * 8)?,
            part: GpuBuf::alloc(ctx, parts * heads * shape.head_dim * 4)?,
            total: GpuBuf::alloc(ctx, shape.n_layers * heads * 8)?,
            lists: None,
        })
    }

    /// Takes the memory for lists of blocks, unless it is there already.
    // tl: implements ferrous-fork/REQ-0032
    pub fn make_room_for_lists(&mut self, ctx: &CudaContext) -> Result<(), String> {
        if self.lists.is_none() {
            let (s, lists) = (&self.shape, self.shape.n_layers * self.shape.n_kv);
            let entries = lists * (s.max_seq / W + 2);
            self.lists = Some(Room {
                offs: GpuBuf::alloc(ctx, (lists + 1) * 4)?,
                entries: GpuBuf::alloc(ctx, entries * size_of::<Entry>())?,
                mass: GpuBuf::alloc(ctx, entries * s.group() * 8)?,
                shares: GpuBuf::alloc(ctx, entries * 4)?,
                h_offs: PinnedBuf::alloc(ctx, (lists + 1) * 4)?,
                h_entries: PinnedBuf::alloc(ctx, entries * size_of::<Entry>())?,
                h_shares: PinnedBuf::alloc(ctx, entries * 4)?,
            });
        }
        Ok(())
    }

    pub fn has_room_for_lists(&self) -> bool {
        self.lists.is_some()
    }

    fn room(&self) -> &Room {
        self.lists.as_ref().expect("make_room_for_lists comes before the first list")
    }

    pub fn free(&mut self, ctx: &CudaContext) {
        for b in [&mut self.meta, &mut self.part, &mut self.total] {
            b.free_with(ctx);
        }
        if let Some(mut r) = self.lists.take() {
            for b in [&mut r.offs, &mut r.entries, &mut r.mass, &mut r.shares] {
                b.free_with(ctx);
            }
            for b in [&mut r.h_offs, &mut r.h_entries, &mut r.h_shares] {
                b.free_with(ctx);
            }
        }
    }

    /// Thread blocks per key head (and per 8 tokens of a batch), about two for every unit of the card. Each leaves one part per query head and token.
    fn cut(units: usize, n_kv: usize, batch: usize) -> usize {
        (2 * units / (n_kv * batch.div_ceil(WARPS))).clamp(1, MAX_PARTS)
    }

    // tl: implements ferrous-fork/REQ-0004
    pub fn launch(&self, ctx: &CudaContext, j: &Job, lists: Lists) -> Result<(), String> {
        let s = &self.shape;
        if j.batch == 0 || j.batch > s.max_batch || j.layer >= s.n_layers {
            return Err(format!("shared reads: a batch of {} in layer {} was not planned for", j.batch, j.layer));
        }
        let parts = Self::cut(self.units, s.n_kv, j.batch);
        let per_head = (lists == Lists::PerHead) as i32;
        let (offs, entries, mass) = if lists == Lists::All {
            (0, 0, 0)
        } else {
            let r = self.room();
            (r.offs.ptr, r.entries.ptr, if per_head == 1 { r.mass.ptr } else { 0 })
        };
        let list = (if lists == Lists::PerHead { j.layer * s.n_kv } else { j.layer }) as i32;
        let (n_kv, start, batch, n_parts) = (s.n_kv as i32, j.start_pos as i32, j.batch as i32, parts as i32);
        let total = self.total.ptr + (j.layer * s.n_heads * 8) as u64;
        let (n_q, head_dim) = (s.n_heads as i32, s.head_dim as i32);
        ctx.launch(
            if j.batch == 1 { self.fn_token } else { self.fn_text },
            (parts as u32, s.n_kv as u32, j.batch.div_ceil(WARPS) as u32),
            (32 * WARPS as u32, 1, 1),
            0,
            ctx.compute_stream,
            &mut args![j.q, j.k, j.v, offs, entries, mass, self.meta.ptr, self.part.ptr, n_kv, start, j.d_pos, batch, list, per_head, j.scale],
        )?;
        ctx.launch(
            self.fn_merge,
            (s.n_heads as u32, j.batch as u32, 1),
            (128, 1, 1),
            0,
            ctx.compute_stream,
            &mut args![self.meta.ptr, self.part.ptr, total, j.out, j.out_q8, n_q, head_dim, n_parts],
        )
    }

    /// After the last layer of a token with lists per head: how much attention every block got.
    pub fn launch_report(&self, ctx: &CudaContext) -> Result<(), String> {
        let (lists, group, r) = (self.shape.n_layers * self.shape.n_kv, self.shape.group() as i32, self.room());
        ctx.launch(
            self.fn_report,
            (lists as u32, 1, 1),
            (128, 1, 1),
            0,
            ctx.compute_stream,
            &mut args![r.offs.ptr, r.mass.ptr, self.total.ptr, r.shares.ptr, group],
        )
    }

    /// Room for the lists of the next launch: where each one starts, and all of them one behind the other.
    pub fn lists(&mut self) -> (&mut [u32], &mut [Entry]) {
        let r = self.room();
        unsafe {
            (
                std::slice::from_raw_parts_mut(r.h_offs.ptr.cast(), r.h_offs.len / 4),
                std::slice::from_raw_parts_mut(r.h_entries.ptr.cast(), r.h_entries.len / size_of::<Entry>()),
            )
        }
    }

    /// Sends the lists to the card. They must not be touched until the stream was waited for.
    pub fn send_lists(&self, ctx: &CudaContext, n_lists: usize, n_entries: usize) -> Result<(), String> {
        let r = self.room();
        ctx.h2d_async(r.offs.ptr, r.h_offs.ptr, (n_lists + 1) * 4, ctx.compute_stream)?;
        ctx.h2d_async(r.entries.ptr, r.h_entries.ptr, n_entries * size_of::<Entry>(), ctx.compute_stream)
    }

    /// Asks for the report. It is there once the stream was waited for.
    pub fn fetch_shares(&self, ctx: &CudaContext, n_entries: usize) -> Result<(), String> {
        let r = self.room();
        ctx.d2h_async(r.h_shares.ptr, r.shares.ptr, n_entries * 4, ctx.compute_stream)
    }

    pub fn shares(&self) -> &[f32] {
        self.room().h_shares.as_f32_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // tl: verifies ferrous-fork/REQ-0004
    #[test]
    fn the_driver_gets_the_kernels_of_one_shape() {
        let all = std::str::from_utf8(PTX).unwrap();
        assert_eq!(all.matches(".entry").count(), 34);
        for (g, d) in [(1, 64), (6, 128), (8, 128)] {
            let names = [format!("attn_shared_token_g{g}_d{d}"), format!("attn_shared_text_g{g}_d{d}"), "attn_shared_merge".into(), "attn_shared_report".into()];
            let some = only(all, &names.each_ref().map(String::as_str));
            assert!(some.matches(".entry").count() == 4 && names.iter().all(|n| some.contains(&format!(".entry {n}("))));
            assert!(some.starts_with(&all[..all.find(".entry").unwrap() - 10]) && some.matches('{').count() == some.matches('}').count());
        }
    }
}
