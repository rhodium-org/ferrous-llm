//! What the fork rhodium-org/ferrous-llm adds to the attention: shared reads, guided blocks for replies, and a random butterfly for reading long
//! prompts. The graph in `idd/` says why each part exists. None of this is in the original project.
//!
//! `model.rs` only has hooks: `begin` before a pass through the layers, `launch` where a layer's attention is launched, `end` after the last layer,
//! and `forget` where the conversation goes back.

pub mod bench;
pub mod blocks;
pub mod card;
pub mod cpu;
pub mod read;
#[cfg(test)]
mod tests;

use std::time::Instant;

use crate::cuda::{CuDevicePtr, CudaContext};
use crate::model::{LayerStorage, LlmModel};
use crate::quant::CpuPool;
use blocks::{KEEP, N_MIN, Pick, W, n_old};
use card::{Card, Job, Lists, Shape};
use read::Entry;

/// What was asked for. Without any of it the engine works as the original.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Options {
    /// `--attn-shared`: exact up to rounding
    pub shared: bool,
    /// `--attn-blocks SHARE`: how much of the past a new token reads
    pub blocks: Option<f32>,
    /// `--read-far N`: tokens from in between that the tokens of a long prompt see
    pub read_far: Option<usize>,
}

impl Options {
    pub fn any(&self) -> bool {
        *self != Self::default()
    }

    pub fn check(self) -> Result<Self, String> {
        match self.blocks {
            Some(s) if !(s > 0.0 && s <= 1.0) => Err(format!("--attn-blocks needs a share above 0 and up to 1, not {s}")),
            _ => Ok(self),
        }
    }

    /// A way of reading by its name in `longchat`: normal, shared, b0.25 (blocks), far1024, or several joined by +.
    pub fn named(way: &str) -> Result<Self, String> {
        let mut o = Self::default();
        for part in way.split('+') {
            let bad = |_| format!("unknown way of reading '{way}'");
            match part {
                "normal" => {}
                "shared" => o.shared = true,
                _ if part.starts_with("far") => o.read_far = Some(part[3..].parse().map_err(|e: std::num::ParseIntError| bad(e.to_string()))?),
                _ if part.starts_with('b') => o.blocks = Some(part[1..].parse().map_err(|e: std::num::ParseFloatError| bad(e.to_string()))?),
                _ => return Err(bad(String::new())),
            }
        }
        o.check()
    }
}

/// The blocks of one key head of one layer.
#[derive(Default)]
struct List {
    /// largest share of a head's attention that each block held when it was last read, less for every token since
    held: Vec<f32>,
    /// what the last token read, and where that starts among all lists
    picks: Vec<Pick>,
    at: usize,
    tmp: Vec<f32>,
}

#[derive(Default)]
struct Stats {
    tokens: usize,
    read: usize,
    all: usize,
    full: usize,
    choosing: f64,
    batches: usize,
    batches_far: usize,
    far_read: usize,
    far_all: usize,
    shared: usize,
}

#[derive(Default)]
pub struct Attention {
    opts: Options,
    card: Option<Card>,
    /// layers whose attention runs on the card and can be taken over
    on_card: Vec<bool>,
    /// how this pass through the layers reads; `None`: the original attention
    pass: Option<Lists>,
    /// the next batch of a prompt is not the last one
    more_follows: bool,
    lists: Vec<List>,
    /// position of the token that would continue what `lists` remembers
    next: Option<usize>,
    /// the card was asked for a report about so many blocks
    report: usize,
    stats: Stats,
}

/// Runs `f` on every item, split over the threads of the pool.
fn each<T: Send>(pool: Option<&CpuPool>, items: &mut [T], f: impl Fn(usize, &mut T) + Sync) {
    let Some(pool) = pool else {
        items.iter_mut().enumerate().for_each(|(i, x)| f(i, x));
        return;
    };
    let (n, start) = (items.len(), items.as_mut_ptr() as usize);
    pool.parallel_for(|t, threads| {
        for i in n * t / threads..n * (t + 1) / threads {
            // every item belongs to one thread
            f(i, unsafe { &mut *(start as *mut T).add(i) });
        }
    });
}

/// changes with the token, a repeated run draws the same
fn seed(pos: usize, list: usize) -> u32 {
    (pos as u32).wrapping_mul(0x9E3779B1).wrapping_add((list as u32).wrapping_mul(0x85EBCA6B))
}

impl Attention {
    /// Before a pass: decides how it reads, and for lists of blocks chooses and sends them.
    pub fn begin(&mut self, ctx: &CudaContext, pool: &CpuPool, pos: usize, batch: usize, is_reply: bool) -> Result<(), String> {
        let more_follows = std::mem::take(&mut self.more_follows);
        self.pass = None;
        if self.card.is_none() {
            return Ok(());
        }
        let all = self.opts.shared.then_some(Lists::All);
        if is_reply && batch == 1 {
            self.stats.tokens += 1;
            self.pass = match self.opts.blocks {
                Some(share) => self.choose_for_token(ctx, pool, share, pos)?,
                None => all,
            };
        } else {
            self.forget();
            if !is_reply {
                self.stats.batches += 1;
                self.pass = match self.opts.read_far {
                    Some(far) if read::applies(far, pos + batch, batch, !more_follows) => self.choose_for_batch(ctx, far, pos, batch)?,
                    _ => all,
                };
            }
        }
        self.stats.shared += (self.pass == Some(Lists::All)) as usize;
        Ok(())
    }

    // tl: implements ferrous-fork/REQ-0006, ferrous-fork/REQ-0009, ferrous-fork/REQ-0011
    fn choose_for_token(&mut self, ctx: &CudaContext, pool: &CpuPool, share: f32, pos: usize) -> Result<Option<Lists>, String> {
        let (t, Some(card)) = (Instant::now(), &mut self.card) else { return Ok(None) };
        let (n_cells, n_kv) = (pos + 1, card.shape.n_kv);
        let (n_all, n_old) = (n_cells.div_ceil(W), n_old(n_cells));
        let known = self.next == Some(pos);
        let on_card = &self.on_card;
        // starting the threads is not worth it for little work
        let pool = (self.lists.len() * n_all > 8000).then_some(pool);
        if known && self.report > 0 {
            let shares = card.shares();
            each(pool, &mut self.lists, |_, l| {
                for (p, &s) in l.picks.iter().zip(&shares[l.at..]) {
                    let h = &mut l.held[p.block as usize];
                    *h = (s / p.weight).max(KEEP * *h); // the kernel counted the weight in
                }
            });
        }
        let some = known && share < 1.0 && n_old >= N_MIN;
        each(pool, &mut self.lists, |i, l| {
            l.picks.clear();
            if !on_card[i / n_kv] {
                return;
            }
            if !known {
                l.held.clear();
            }
            if l.held.len() < n_all {
                l.held.resize(n_all + 32, 0.0);
            }
            blocks::choose(share, if some { &l.held[..n_old] } else { &[] }, n_cells, seed(pos, i), &mut l.tmp, &mut l.picks);
        });
        let (offs, entries) = card.lists();
        let mut n = 0;
        for (l, off) in self.lists.iter_mut().zip(offs.iter_mut()) {
            *off = n as u32;
            l.at = n;
            n += l.picks.len();
        }
        offs[self.lists.len()] = n as u32;
        let to = entries.as_mut_ptr() as usize;
        each(pool, &mut self.lists, |_, l| {
            for (k, p) in l.picks.iter().enumerate() {
                let e = Entry { block: p.block, log_weight: if p.weight > 1.0 { p.weight.ln() } else { 0.0 } };
                // the stretch from l.at on belongs to this list alone
                unsafe { (to as *mut Entry).add(l.at + k).write(e) };
            }
        });
        card.send_lists(ctx, self.lists.len(), n)?;
        self.next = Some(pos + 1);
        self.report = n;
        let all = on_card.iter().filter(|&&c| c).count() * n_kv * n_all;
        self.stats.read += n;
        self.stats.all += all;
        self.stats.full += (n == all) as usize;
        self.stats.choosing += t.elapsed().as_secs_f64();
        Ok(Some(Lists::PerHead))
    }

    // tl: implements ferrous-fork/REQ-0012
    fn choose_for_batch(&mut self, ctx: &CudaContext, far: usize, pos: usize, batch: usize) -> Result<Option<Lists>, String> {
        let Some(card) = &mut self.card else { return Ok(None) };
        let n_layers = card.shape.n_layers;
        let (offs, entries) = card.lists();
        let (mut list, mut n) = (Vec::new(), 0);
        for l in 0..n_layers {
            offs[l] = n as u32;
            if self.on_card[l] {
                read::choose(far, pos + batch, batch, seed(pos, l), &mut list);
                entries[n..n + list.len()].copy_from_slice(&list);
                n += list.len();
                self.stats.far_all += (pos + batch).div_ceil(W);
            }
        }
        offs[n_layers] = n as u32;
        card.send_lists(ctx, n_layers, n)?;
        self.stats.batches_far += 1;
        self.stats.far_read += n;
        Ok(Some(Lists::PerLayer))
    }

    /// Launches the attention of a layer, or says that the original one is wanted. May be called while a graph is recorded: nothing depends on the
    /// position or on the lengths of the lists, the kernels read them from the memory of the card.
    pub fn launch(&self, ctx: &CudaContext, mut job: Job) -> Result<bool, String> {
        let (Some(lists), Some(card), Some(true)) = (self.pass, &self.card, self.on_card.get(job.layer)) else { return Ok(false) };
        job.lists = lists;
        card.launch(ctx, &job)?;
        Ok(true)
    }

    /// After the last layer on the card, before the stream is waited for.
    pub fn end(&self, ctx: &CudaContext) -> Result<(), String> {
        match (&self.card, self.pass) {
            (Some(card), Some(Lists::PerHead)) => {
                card.launch_report(ctx)?;
                card.fetch_shares(ctx, self.report)
            }
            _ => Ok(()),
        }
    }

    /// The conversation goes back, is cut or becomes another one: the next token reads everything.
    // tl: implements ferrous-fork/REQ-0009
    pub fn forget(&mut self) {
        self.next = None;
        self.report = 0;
    }

    /// The next batch of the prompt does not ask for output, more of the prompt follows.
    pub fn more_follows(&mut self) {
        self.more_follows = true;
    }

    pub fn options(&self) -> &Options {
        &self.opts
    }

    /// One line that shows whether a method was at work, or nothing if none was asked for.
    // tl: implements ferrous-fork/REQ-0015
    pub fn summary(&self) -> Option<String> {
        let (o, s) = (&self.opts, &self.stats);
        if !o.any() {
            return None;
        }
        let of = |a: usize, b: usize| if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 };
        let mut parts = Vec::new();
        if o.shared {
            parts.push(format!("shared reads in {} of {} passes", s.shared, s.tokens + s.batches));
        }
        if o.blocks.is_some() {
            let ms = 1e3 * s.choosing / s.tokens.max(1) as f64;
            parts.push(format!("blocks: {:.1}% of the past read for {} tokens, {} of them in full, choosing took {ms:.2} ms per token", of(s.read, s.all), s.tokens, s.full));
        }
        if o.read_far.is_some() {
            parts.push(format!("far tokens: {} of {} batches read {:.1}% of the past", s.batches_far, s.batches, of(s.far_read, s.far_all)));
        }
        Some(format!("Attention   : {}", parts.join(" | ")))
    }

    pub fn free(&mut self, ctx: &CudaContext) {
        if let Some(mut c) = self.card.take() {
            c.free(ctx);
        }
    }
}

/// The addresses of one layer's attention, as `launch_gpu_attn_block` has them.
#[allow(clippy::too_many_arguments)]
pub fn job(layer: usize, q: CuDevicePtr, k: CuDevicePtr, v: CuDevicePtr, out: CuDevicePtr, out_q8: CuDevicePtr, start_pos: usize, d_pos: CuDevicePtr, batch: usize, scale: f32) -> Job {
    Job { layer, q, k, v, out, out_q8, start_pos, d_pos, batch, scale, lists: Lists::All }
}

impl LlmModel {
    /// Changes how the past is read from now on. What was remembered and what was recorded with another way is dropped.
    // tl: implements ferrous-fork/REQ-0001, ferrous-fork/REQ-0003
    pub fn set_attention(&mut self, opts: &Options) -> Result<(), String> {
        let opts = opts.clone().check()?;
        self.attn.forget();
        self.attn.stats = Stats::default();
        if opts == self.attn.opts {
            return Ok(());
        }
        self.drop_graphs()?;
        self.attn.opts = opts;
        if !self.attn.opts.any() || self.attn.card.is_some() {
            return Ok(());
        }
        let c = &self.cfg;
        let n_kv = c.kv_heads_per_layer.iter().copied().find(|&n| n > 0).unwrap_or(0);
        let shape = Shape { n_layers: c.n_layers, n_heads: c.n_heads, n_kv, head_dim: c.head_dim, max_seq: self.kv.max_seq, max_batch: self.scratch.max_batch };
        let mut why = shape.refused();
        if c.attn_logit_softcap > 0.0 {
            why = Some("the scores are capped");
        }
        let (mut on_card, mut other) = (Vec::new(), None);
        for (l, layer) in self.layers.iter().enumerate() {
            let g = match layer {
                LayerStorage::Gpu(g) => Some(g),
                LayerStorage::CpuTiered(m) => m.boundary_gpu.as_deref(),
            };
            let no = match g {
                None => Some("on the processor"),
                Some(g) if !g.has_attn => Some("no attention there"),
                Some(g) if g.is_sliding_window => Some("sliding window"),
                Some(g) if g.attn_sinks.is_some() => Some("attention sinks"),
                Some(_) if c.kv_heads_per_layer[l] != n_kv => Some("another number of key heads"),
                Some(_) => None,
            };
            on_card.push(no.is_none());
            other = other.or(no.map(|w| (l, w)));
        }
        if why.is_some() || !on_card.contains(&true) {
            eprintln!("[attn] The normal attention is kept in all layers: {}", why.or(other.map(|o| o.1)).unwrap_or("no layer to work on"));
            return Ok(());
        }
        if let Some((l, w)) = other {
            eprintln!("[attn] {} of {} layers keep the normal attention, the first is layer {l}: {w}", on_card.iter().filter(|x| !**x).count(), c.n_layers);
        }
        self.attn.lists = (0..c.n_layers * n_kv).map(|_| List::default()).collect();
        self.attn.on_card = on_card;
        self.attn.card = Some(Card::new(&self.cuda, shape)?);
        Ok(())
    }
}
