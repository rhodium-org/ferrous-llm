//! What the fork rhodium-org/ferrous-llm adds to the attention: shared reads, guided blocks for replies, and a random butterfly for reading long
//! prompts. The graph in `idd/` says why each part exists. None of this is in the original project.
//!
//! `model.rs` only has hooks: `begin` before a pass through the layers, `launch` where a layer's attention is launched on the card, `end` after the last
//! layer there, `on_processor` for layers that are not on the card, and `forget` where the conversation goes back.

pub mod bench;
pub mod blocks;
pub mod card;
pub mod cpu;
pub mod read;
#[cfg(test)]
mod tests;
pub mod words;

use std::time::Instant;

use crate::cuda::CudaContext;
use crate::model::{LayerStorage, LlmModel};
use crate::quant::CpuPool;
use blocks::{KEEP, N_MIN, Pick, W, n_old};
use card::{Card, Job, Lists, Shape};
use cpu::CpuJob;
use read::Entry;
use words::Words;

/// What was asked for. `default()` is the way called normal in `longchat`: on the card the kernel of the original engine, on the processor its bits.
/// The commands start from `standard()`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Options {
    /// `--no-attn-shared`: the attention of the original engine, on the processor its loops as well
    pub original: bool,
    /// keys and values are read once for all heads that share them: exact up to rounding
    pub shared: bool,
    /// `--attn-blocks SHARE`: how much of the past a new token reads
    pub blocks: Option<f32>,
    /// `--read-far N`: tokens from in between that the tokens of a long prompt see
    pub read_far: Option<usize>,
    /// the most that a block drawn for them counts
    pub read_limit: Option<f32>,
    /// half of them are chosen by the rare words of what is read
    pub by_words: bool,
}

impl Options {
    /// What a command starts from. Nothing that approximates ever belongs here.
    // tl: implements ferrous-fork/REQ-0030, ferrous-fork/REQ-0031
    pub fn standard() -> Self {
        Self { shared: true, ..Self::default() }
    }

    /// `--attn-shared` and `--no-attn-shared`
    pub fn share(&mut self, yes: bool) {
        (self.shared, self.original) = (yes, !yes);
    }

    /// `--read-far N`. In `longchat` this is farN+max16+words, and farN alone is random with full weights, as in the first results.
    // tl: implements ferrous-fork/REQ-0012, ferrous-fork/REQ-0027, ferrous-fork/REQ-0033
    pub fn far(&mut self, n: usize) {
        (self.read_far, self.read_limit, self.by_words) = (Some(n), Some(read::LIMIT), true);
    }

    /// For a second model that makes guesses: as quick as the first one, but it reads everything.
    pub fn for_guesses(&self) -> Self {
        Self { shared: self.shared, original: self.original, ..Self::default() }
    }

    /// Does anything of this change how the past is read?
    pub fn any(&self) -> bool {
        self.shared || self.approximates()
    }

    /// Is a part of the past left out, so that there are lists of what is read?
    fn approximates(&self) -> bool {
        self.blocks.is_some() || self.read_far.is_some()
    }

    pub fn check(self) -> Result<Self, String> {
        match self.blocks {
            Some(s) if !(s > 0.0 && s <= 1.0) => Err(format!("--attn-blocks needs a share above 0 and up to 1, not {s}")),
            _ if self.original && self.any() => Err("reading as the original does (--no-attn-shared) goes with no other way of reading".into()),
            _ if self.read_limit.is_some_and(|x| self.read_far.is_none() || !(x >= 1.0)) => Err("a limit needs far tokens, and is at least 1".into()),
            _ if self.by_words && self.read_far.is_none() => Err("words lead to far tokens, so it needs some".into()),
            _ => Ok(self),
        }
    }

    /// A way of reading by its name in `longchat`: normal, original, shared, b0.25 (blocks), far1024 (at random), max16 (a limit for these), words (half
    /// of them by rare words), or several joined by +.
    pub fn named(way: &str) -> Result<Self, String> {
        let mut o = Self::default();
        for part in way.split('+') {
            let bad = |_| format!("unknown way of reading '{way}'");
            match part {
                "normal" => {}
                "original" => o.original = true,
                "shared" => o.shared = true,
                "words" => o.by_words = true,
                _ if part.starts_with("far") => o.read_far = Some(part[3..].parse().map_err(|e: std::num::ParseIntError| bad(e.to_string()))?),
                _ if part.starts_with("max") => o.read_limit = Some(part[3..].parse().map_err(|e: std::num::ParseFloatError| bad(e.to_string()))?),
                _ if part.starts_with('b') => o.blocks = Some(part[1..].parse().map_err(|e: std::num::ParseFloatError| bad(e.to_string()))?),
                _ => return Err(bad(String::new())),
            }
        }
        o.check()
    }
}

/// Where the attention of a layer is computed.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Place {
    /// by the original code, whatever was asked for
    Original,
    Card,
    Processor,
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

impl List {
    /// Remembers how much attention the blocks held that were read. A weight was counted in: it is taken out of the block's own attention, but not out of
    /// the sum that this is a share of, as in the llama.cpp fork. Taking it out of both gave no better replies.
    // tl: implements ferrous-fork/REQ-0007
    fn learn(&mut self, shares: &[f32]) {
        for (p, &s) in self.picks.iter().zip(shares) {
            let h = &mut self.held[p.block as usize];
            *h = (s / p.weight).max(KEEP * *h);
        }
    }
}

fn entry(p: &Pick) -> Entry {
    Entry { block: p.block, log_weight: if p.weight > 1.0 { p.weight.ln() } else { 0.0 } }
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
    /// blocks that words chose, the same for all layers
    by_words: usize,
    shared: usize,
}

#[derive(Default)]
pub struct Attention {
    opts: Options,
    card: Option<Card>,
    room: cpu::Room,
    /// of every layer; empty as long as no option was asked for
    place: Vec<Place>,
    n_kv: usize,
    /// query heads on one key head
    group: usize,
    /// how this pass through the layers reads; `None`: the original attention
    pass: Option<Lists>,
    /// tokens of the prompt after the next batch
    follows: usize,
    /// [layer][key head], for a new token
    lists: Vec<List>,
    /// [layer] for a batch of a prompt
    far: Vec<Vec<Entry>>,
    /// of the chat in the memory, and the blocks that they lead this batch to
    words: Words,
    sure: Vec<u32>,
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
    /// Before `tokens` pass through the layers and into the memory at `pos`: decides how they read, and for lists of blocks chooses and sends them.
    pub fn begin(&mut self, ctx: &CudaContext, pool: &CpuPool, pos: usize, tokens: &[u32], is_reply: bool) -> Result<(), String> {
        let (batch, follows) = (tokens.len(), std::mem::take(&mut self.follows));
        // whatever way of reading is used now, a later one may ask for the words
        self.words.follow(pos, tokens);
        self.pass = None;
        if self.place.is_empty() {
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
            self.stats.batches += 1;
            self.pass = match self.opts.read_far {
                // the batches of speculative decoding ask for output
                Some(far) if !is_reply && read::applies(far, pos + batch, batch, follows) => self.choose_for_batch(ctx, far, pos, batch)?,
                _ => all,
            };
        }
        let at_work = self.card.is_some() || self.takes_processor(self.group, batch);
        self.stats.shared += (at_work && self.pass == Some(Lists::All)) as usize;
        Ok(())
    }

    // tl: implements ferrous-fork/REQ-0006, ferrous-fork/REQ-0009, ferrous-fork/REQ-0011, ferrous-fork/REQ-0014
    fn choose_for_token(&mut self, ctx: &CudaContext, pool: &CpuPool, share: f32, pos: usize) -> Result<Option<Lists>, String> {
        let t = Instant::now();
        let (n_cells, n_kv, place) = (pos + 1, self.n_kv, &self.place);
        let (n_all, n_old) = (n_cells.div_ceil(W), n_old(n_cells));
        let known = self.next == Some(pos);
        // starting the threads is not worth it for little work
        let pool = (self.lists.len() * n_all > 8000).then_some(pool);
        if let (true, Some(card)) = (known && self.report > 0, &self.card) {
            let shares = card.shares();
            each(pool, &mut self.lists, |i, l| {
                if place[i / n_kv] == Place::Card {
                    l.learn(&shares[l.at..]);
                }
            });
        }
        let some = known && share < 1.0 && n_old >= N_MIN;
        each(pool, &mut self.lists, |i, l| {
            l.picks.clear();
            if place[i / n_kv] == Place::Original {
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
        self.report = 0;
        if let Some(card) = &mut self.card {
            let (offs, entries) = card.lists();
            let mut n = 0;
            for (i, l) in self.lists.iter_mut().enumerate() {
                offs[i] = n as u32;
                l.at = n;
                n += if place[i / n_kv] == Place::Card { l.picks.len() } else { 0 };
            }
            offs[self.lists.len()] = n as u32;
            let to = entries.as_mut_ptr() as usize;
            each(pool, &mut self.lists, |i, l| {
                if place[i / n_kv] == Place::Card {
                    // the stretch from l.at on belongs to this list alone
                    l.picks.iter().enumerate().for_each(|(k, p)| unsafe { (to as *mut Entry).add(l.at + k).write(entry(p)) });
                }
            });
            card.send_lists(ctx, self.lists.len(), n)?;
            self.report = n;
        }
        self.next = Some(pos + 1);
        let read: usize = self.lists.iter().map(|l| l.picks.len()).sum();
        let all = place.iter().filter(|&&p| p != Place::Original).count() * n_kv * n_all;
        self.stats.read += read;
        self.stats.all += all;
        self.stats.full += (read == all) as usize;
        self.stats.choosing += t.elapsed().as_secs_f64();
        Ok(Some(Lists::PerHead))
    }

    // tl: implements ferrous-fork/REQ-0012, ferrous-fork/REQ-0014, ferrous-fork/REQ-0033
    fn choose_for_batch(&mut self, ctx: &CudaContext, far: usize, pos: usize, batch: usize) -> Result<Option<Lists>, String> {
        let n_layers = self.place.len();
        self.far.resize_with(n_layers, Vec::new);
        let limit = self.opts.read_limit.unwrap_or(f32::INFINITY);
        self.sure.clear();
        if self.opts.by_words {
            read::by_words(&mut self.words, far, pos + batch, batch, &mut self.sure);
            self.stats.by_words += self.sure.len();
        }
        for (l, list) in self.far.iter_mut().enumerate().filter(|(l, _)| self.place[*l] != Place::Original) {
            read::choose(far, limit, pos + batch, batch, seed(pos, l), &self.sure, list);
            self.stats.far_read += list.len();
            self.stats.far_all += (pos + batch).div_ceil(W);
        }
        if let Some(card) = &mut self.card {
            let (offs, entries) = card.lists();
            let mut n = 0;
            for (l, list) in self.far.iter().enumerate() {
                offs[l] = n as u32;
                if self.place[l] == Place::Card {
                    entries[n..n + list.len()].copy_from_slice(list);
                    n += list.len();
                }
            }
            offs[n_layers] = n as u32;
            card.send_lists(ctx, n_layers, n)?;
        }
        self.stats.batches_far += 1;
        Ok(Some(Lists::PerLayer))
    }

    /// Does `on_processor` compute the attention of layers that are not on the card? Otherwise the loops of the original engine do, which give the same
    /// bits: when they were asked for, and for a single token when every query head has keys of its own. Then nothing is shared, and they are faster.
    // tl: implements ferrous-fork/REQ-0005, ferrous-fork/REQ-0029, ferrous-fork/REQ-0032
    pub fn takes_processor(&self, group: usize, batch: usize) -> bool {
        !self.opts.original && (group > 1 || batch > 1 || self.pass == Some(Lists::PerHead))
    }

    /// The attention of a layer that is not on the card. Without an option, or for a layer that keeps the original attention, everything is read.
    pub fn on_processor(&mut self, pool: &CpuPool, layer: usize, job: CpuJob) {
        let n_kv = job.n_kv;
        let pass = if self.place.get(layer) == Some(&Place::Processor) { self.pass } else { None };
        match pass {
            Some(Lists::PerHead) => {
                let own = &mut self.lists[layer * n_kv..][..n_kv];
                let entries: Vec<Vec<Entry>> = own.iter().map(|l| l.picks.iter().map(entry).collect()).collect();
                cpu::attend(pool, job, &entries.iter().map(Vec::as_slice).collect::<Vec<_>>(), &mut self.room);
                own.iter_mut().zip(&self.room.shares).for_each(|(l, s)| l.learn(s));
            }
            Some(Lists::PerLayer) => cpu::attend(pool, job, &vec![self.far[layer].as_slice(); n_kv], &mut self.room),
            _ => {
                let all: Vec<Entry> = (0..(job.pos + job.batch).div_ceil(W)).map(|b| Entry { block: b as u32, log_weight: 0.0 }).collect();
                cpu::attend(pool, job, &vec![all.as_slice(); n_kv], &mut self.room);
            }
        }
    }

    /// Launches the attention of a layer, or says that the original one is wanted. May be called while a graph is recorded: nothing depends on the
    /// position or on the lengths of the lists, the kernels read them from the memory of the card.
    pub fn launch(&self, ctx: &CudaContext, job: &Job) -> Result<bool, String> {
        let (Some(lists), Some(card), Some(Place::Card)) = (self.pass, &self.card, self.place.get(job.layer)) else { return Ok(false) };
        card.launch(ctx, job, lists)?;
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

    /// So many tokens of the prompt come after the next batch. Without this it counts as the last one.
    pub fn follows(&mut self, tokens: usize) {
        self.follows = tokens;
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
        if self.place.is_empty() {
            return Some("Attention   : as in the original engine, no layer of this model can be read in another way".into());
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
            let by_words = if o.by_words { format!(", {} blocks by words", s.by_words) } else { String::new() };
            parts.push(format!("far tokens: {} of {} batches read {:.1}% of the past{by_words}", s.batches_far, s.batches, of(s.far_read, s.far_all)));
        }
        Some(format!("Attention   : {}", parts.join(" | ")))
    }

    pub fn free(&mut self, ctx: &CudaContext) {
        if let Some(mut c) = self.card.take() {
            c.free(ctx);
        }
    }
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
        let (any, lists) = (opts.any(), opts.approximates());
        self.attn.opts = opts;
        if any && self.attn.place.is_empty() {
            self.place_attention()?;
        }
        match &mut self.attn.card {
            Some(card) if lists => card.make_room_for_lists(&self.cuda),
            _ => Ok(()),
        }
    }

    /// Decides for every layer where its attention is computed, and gets the kernels for the card.
    // tl: implements ferrous-fork/REQ-0003, ferrous-fork/REQ-0030, ferrous-fork/REQ-0032
    fn place_attention(&mut self) -> Result<(), String> {
        let c = &self.cfg;
        let n_kv = c.kv_heads_per_layer.iter().copied().find(|&n| n > 0).unwrap_or(1);
        let shape = Shape { n_layers: c.n_layers, n_heads: c.n_heads, n_kv, head_dim: c.head_dim, max_seq: self.kv.max_seq, max_batch: self.scratch.max_batch };
        // what keeps a layer from being read in another way, and otherwise where it is
        const NONE: &str = "no attention there";
        let place = |l: usize, layer: &LayerStorage| -> Result<Place, &'static str> {
            let (gpu, window, sinks, attention) = match layer {
                LayerStorage::Gpu(g) => (true, g.is_sliding_window, g.attn_sinks.is_some(), g.has_attn),
                LayerStorage::CpuTiered(m) => (m.boundary_gpu.is_some(), m.is_sliding_window, false, true),
            };
            match shape.refused() {
                _ if !attention => Err(NONE),
                _ if c.attn_logit_softcap > 0.0 => Err("the scores are capped"),
                _ if window => Err("sliding window"),
                _ if sinks => Err("attention sinks"),
                _ if c.kv_heads_per_layer[l] != n_kv => Err("another number of key heads"),
                Some(why) if gpu => Err(why),
                _ if gpu => Ok(Place::Card),
                _ if c.head_dim % 8 != 0 => Err("the heads do not have a multiple of 8 values"),
                _ => Ok(Place::Processor),
            }
        };
        let places: Vec<_> = self.layers.iter().enumerate().map(|(l, x)| place(l, x)).collect();
        let kept: Vec<_> = places.iter().enumerate().filter_map(|(l, p)| p.err().filter(|&w| w != NONE).map(|w| (l, w))).collect();
        if let Some((l, why)) = kept.first() {
            eprintln!("[attn] {} of {} layers keep the original attention, the first is layer {l}: {why}", kept.len(), c.n_layers);
        }
        self.attn.place = places.into_iter().map(|p| p.unwrap_or(Place::Original)).collect();
        (self.attn.n_kv, self.attn.group) = (n_kv, shape.group());
        self.attn.lists = (0..c.n_layers * n_kv).map(|_| List::default()).collect();
        if self.attn.place.iter().all(|&p| p == Place::Original) {
            // no layer takes part, and nothing may look as if one did
            self.attn.place.clear();
            return Ok(());
        }
        let count = |x: Place| self.attn.place.iter().filter(|&&p| p == x).count();
        let (card, processor, t) = (count(Place::Card), count(Place::Processor), Instant::now());
        if card > 0 {
            let new = Card::new(&self.cuda, shape).map_err(|e| format!("shared reads cannot start on the card, --no-attn-shared does without them: {e}"))?;
            self.attn.card = Some(new);
        }
        eprintln!("[attn] Shared reads in {card} layers on the card and {processor} on the processor (as the original: --no-attn-shared), kernels ready in {:.2} s", t.elapsed().as_secs_f64());
        Ok(())
    }
}
