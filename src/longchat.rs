//! `ferrous-llm longchat`: reads each long chat of a file once and answers it in several ways, all from the same memory, so that only the
//! way of answering differs. Part of the fork rhodium-org/ferrous-llm, not of the original project.
//!
//! The file has one chat per line: the number of tokens, then the token ids. Everything but the last token is read; the last one is given to
//! every way of answering, so that also the first word of the reply is its own choice. Output, one line each:
//!   read CHAT TOKENS SECONDS WAY | tokens per second in each fifth of the text
//!   attn TOKENS ms of the attention of all layers on the card, alone: for one new token, for a batch of a prompt
//!   WAY CHAT TOKENS MS SAME N | token ids of the reply        MS: median per token. SAME: how often of N times the next word is the one of the
//!                                                             first way, when both follow the reply of the first way
//!   text WAY CHAT "..."                                       with --text: the reply as a string in JSON, without the token that ends it
//!   at WAY CHAT TOKENS ROUND MS                               with --at: the time per token when only so much was read
//!   batch WAY CHAT TOKENS ROUND MS SIZE                       with --batches: the time to read the last SIZE tokens up to there, as part of a prompt
//!   work read|WAY CHAT ...                                    what the way of reading did, see `Attention::summary`; with --at, reading counts afresh
//!                                                             after every stop
//! Ways: normal (on the card the kernel of the original engine), shared (what the other commands start from), b0.25 (--attn-blocks 0.25), or several of
//! them joined by +. far4096+max16+words is --read-far 4096: half of the far tokens by rare words, and no random block counts more than 16 times; far4096
//! alone is random with full weights. original (--no-attn-shared): like normal, but on the processor with the loops of the original engine; there normal
//! has shared reads, which give the same bits
// tl: implements ferrous-fork/REQ-0016, ferrous-fork/REQ-0017, ferrous-fork/REQ-0029

use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

use crate::attn::Options;
use crate::cuda::CudaContext;
use crate::gpu_ops::GpuKernels;
use crate::model::{LayerStorage, LlmModel, LoadOptions};
use crate::profiler::RunStats;

const USAGE: &str = "usage: ferrous-llm longchat --model FILE --chats FILE [--ways normal,...] [--read WAY] [--max-tokens 100] [--rounds 1]
  [--at 1000,6000] [--first 0] [--step 1] [--ctx N] [--max-batch 16] [--threads N] [--vram-mb N] [--cpu-only] [--text] [--attn-alone]
  [--backend cuda|cpu] [--rest SECONDS] [--batches 3]";

struct Args {
    model: String,
    chats: String,
    ways: Vec<String>,
    read: String,
    n_gen: usize,
    rounds: usize,
    at: Vec<usize>,
    first: usize,
    step: usize,
    text: bool,
    alone: bool,
    /// on the processor, without a card
    no_card: bool,
    /// a pause before each way, for a laptop that slows down when it is hot
    rest: usize,
    /// how often a batch of the prompt is read again in every way at the lengths of `at`, and at the end
    batches: usize,
    load: LoadOptions,
}

fn parse(args: &[String]) -> Result<Args, String> {
    let mut a = Args {
        model: String::new(),
        chats: String::new(),
        ways: vec!["normal".into()],
        read: "normal".into(),
        n_gen: 100,
        rounds: 1,
        at: Vec::new(),
        first: 0,
        step: 1,
        text: false,
        alone: false,
        no_card: false,
        rest: 0,
        batches: 0,
        load: LoadOptions { max_ctx: 0, ..Default::default() },
    };
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--cpu-only" => a.load.force_cpu_only = true,
            "--text" => a.text = true,
            "--attn-alone" => a.alone = true,
            _ => {
                let v = it.next().ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
                let n = || v.parse::<usize>().map_err(|_| format!("bad number for {flag}: {v}"));
                match flag.as_str() {
                    "--model" => a.model = v.clone(),
                    "--chats" => a.chats = v.clone(),
                    "--ways" => a.ways = v.split(',').map(str::to_string).collect(),
                    "--read" => a.read = v.clone(),
                    "--max-tokens" => a.n_gen = n()?,
                    "--rounds" => a.rounds = n()?.max(1),
                    "--at" => a.at = v.split(',').map(|x| x.parse().map_err(|_| format!("bad --at {v}"))).collect::<Result<_, _>>()?,
                    "--first" => a.first = n()?,
                    "--step" => a.step = n()?.max(1),
                    "--ctx" => a.load.max_ctx = n()?,
                    "--max-batch" => a.load.max_batch = n()?,
                    "--threads" => a.load.cpu_threads = n()?,
                    "--vram-mb" => a.load.vram_budget_mb = n()?,
                    "--rest" => a.rest = n()?,
                    "--batches" => a.batches = n()?,
                    "--backend" if v == "cpu" || v == "cuda" => {
                        a.no_card = v == "cpu";
                        a.load.force_cpu_only |= a.no_card;
                    }
                    _ => return Err(format!("unknown option {flag}\n{USAGE}")),
                }
            }
        }
    }
    if a.model.is_empty() || a.chats.is_empty() {
        return Err(USAGE.into());
    }
    Ok(a)
}

fn read_chats(path: &str) -> Result<Vec<Vec<u32>>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    let mut chats = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let ids = line.split_whitespace().map(str::parse).collect::<Result<Vec<u32>, _>>().map_err(|e| format!("{path}, line {}: {e}", i + 1))?;
        if ids.len() < 3 || ids[0] as usize != ids.len() - 1 {
            return Err(format!("{path}, line {}: the first number has to be the number of tokens that follow", i + 1));
        }
        chats.push(ids[1..].to_vec());
    }
    Ok(chats)
}

/// Makes the model read or answer in the way called so.
fn switch(model: &mut LlmModel, way: &str) -> Result<(), String> {
    model.set_attention(&Options::named(way)?)
}

pub fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    if v.is_empty() { 0.0 } else { v[v.len() / 2] }
}

/// as a string in JSON
fn quoted(s: &str) -> String {
    let mut q = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => q.extend(['\\', c]),
            c if (c as u32) < 32 => q.push_str(&format!("\\u{:04x}", c as u32)),
            c => q.push(c),
        }
    }
    q + "\""
}

struct Reply {
    tokens: Vec<u32>,
    ms: Vec<f64>,
}

/// Where every way of answering starts from: what was read, up to a position.
struct Start {
    pos: usize,
    /// of the short convolutions, which going back does not bring back
    states: Vec<Vec<u8>>,
}

impl Start {
    fn here(model: &LlmModel) -> Result<Self, String> {
        Ok(Self { pos: model.kv.pos, states: model.snapshot_conv_states()? })
    }

    fn go_back(&self, model: &mut LlmModel) -> Result<(), String> {
        model.rollback_kv(self.pos);
        model.restore_conv_states(&self.states)
    }
}

/// Continues from `start` with the token `last`: up to `n` tokens of its own, or along `path`, where the choices are recorded but not followed.
fn answer(model: &mut LlmModel, start: &Start, last: u32, n: usize, path: Option<&[u32]>) -> Result<Reply, String> {
    start.go_back(model)?;
    let (mut stats, mut tok) = (RunStats::default(), last);
    let mut r = Reply { tokens: Vec::new(), ms: Vec::new() };
    for i in 0..path.map_or(n, <[u32]>::len) {
        let t = Instant::now();
        let next = model.forward_tokens(&[tok], true, true, &mut stats)?.0.ok_or("no choice came back")?;
        r.ms.push(t.elapsed().as_secs_f64() * 1e3);
        r.tokens.push(next);
        tok = path.map_or(next, |p| p[i]);
        if path.is_none() && model.tokenizer.is_stop(next) {
            break;
        }
    }
    Ok(r)
}

/// Reads the last batch before `pos` again and again as a part of a prompt that goes on for `follows` tokens, ms for the batch. Afterwards the memory
/// holds what this way of reading left there.
fn read_again(model: &mut LlmModel, chat: &[u32], pos: usize, batch: usize, times: usize, follows: usize) -> Result<f64, String> {
    let mut ms = Vec::new();
    for _ in 0..times {
        model.rollback_kv(pos - batch);
        model.attn.follows(follows);
        let t = Instant::now();
        model.forward_tokens(&chat[pos - batch..pos], false, false, &mut RunStats::default())?;
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    Ok(median(&ms))
}

/// The original attention of all layers on the card and nothing else, ms. The time does not depend on what the queries are.
fn attention_alone(model: &LlmModel, pos: usize, batch: usize) -> Result<f64, String> {
    let (c, s, cuda) = (&model.cfg, &model.scratch, &model.cuda);
    let mut ms = Vec::new();
    for i in 0..12 {
        let t = Instant::now();
        for l in 0..c.n_layers {
            let (Some(k), Some(v), LayerStorage::Gpu(g)) = (&model.kv.k_layers[l], &model.kv.v_layers[l], &model.layers[l]) else { continue };
            let window = if g.is_sliding_window { c.sliding_window as i32 } else { 0 };
            model.kernels.gqa_attention_f16_softcap(
                cuda, s.q.ptr, k.ptr, v.ptr, 0, 0, s.attn_out.ptr, 0, c.n_heads as i32, c.kv_heads_per_layer[l] as i32, c.head_dim as i32,
                (pos + 1 - batch) as i32, 0, window, c.attn_scale, c.attn_logit_softcap, batch as i32, cuda.compute_stream,
            )?;
        }
        cuda.sync_stream(cuda.compute_stream)?;
        if i >= 2 {
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    Ok(median(&ms))
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut a = parse(args)?;
    let chats = read_chats(&a.chats)?;
    let chosen: Vec<usize> = (a.first..chats.len()).step_by(a.step).collect();
    let longest = chosen.iter().map(|&i| chats[i].len()).max().ok_or("no chat chosen")?;
    if a.load.max_ctx == 0 {
        a.load.max_ctx = longest + a.n_gen + 8;
    }
    let cuda = Arc::new(if a.no_card { CudaContext::without_card() } else { CudaContext::new(0)? });
    let kernels = Arc::new(GpuKernels::load(&cuda)?);
    let mut model = LlmModel::load(&a.model, cuda, kernels, &a.load)?;
    if a.batches > 0 && model.kv.conv_states.iter().any(Option::is_some) {
        return Err("--batches: a model with short convolutions cannot read a batch again".into());
    }
    let (batch, mut out) = (model.scratch.max_batch, std::io::stdout());
    let mut say = |s: String| {
        let _ = writeln!(out, "{s}");
        let _ = out.flush();
    };

    for &ic in &chosen {
        let chat = &chats[ic];
        let n = chat.len() - 1;
        if n + a.n_gen + 2 > model.kv.max_seq {
            return Err(format!("chat {ic} has {n} tokens, which does not fit into a memory of {}", model.kv.max_seq));
        }
        model.reset_cache()?;
        switch(&mut model, &a.read)?;
        let mut stops: Vec<usize> = a.at.iter().copied().filter(|&x| x > 0 && x < n).collect();
        stops.sort_unstable();
        let (mut pos, mut fifths, mut stats) = (0, [(0usize, 0.0f64); 5], RunStats::default());
        while pos < n {
            let mut end = (pos + batch).min(n);
            if let Some(&s) = stops.first() {
                end = end.min(s);
            }
            let t = Instant::now();
            model.attn.follows(n - end);
            model.forward_tokens(&chat[pos..end], false, end == n, &mut stats)?;
            let f = &mut fifths[pos * 5 / n];
            f.0 += end - pos;
            f.1 += t.elapsed().as_secs_f64();
            pos = end;
            if stops.first() == Some(&pos) {
                stops.remove(0);
                // every way starts to count afresh
                if let Some(line) = model.attn.summary() {
                    say(format!("work read {ic} up to {pos} {line}"));
                }
                if a.alone {
                    say(format!("attn {pos} {:.2} {:.2}", attention_alone(&model, pos, 1)?, attention_alone(&model, pos, batch.min(pos))?));
                }
                let start = Start::here(&model)?;
                for round in 1..=a.rounds {
                    for way in &a.ways {
                        std::thread::sleep(std::time::Duration::from_secs(a.rest as u64));
                        switch(&mut model, way)?;
                        let r = answer(&mut model, &start, chat[pos], a.n_gen, None)?;
                        say(format!("at {way} {ic} {pos} {round} {:.2}", median(&r.ms)));
                    }
                    for way in a.ways.iter().filter(|_| a.batches > 0 && pos >= batch) {
                        std::thread::sleep(std::time::Duration::from_secs(a.rest as u64));
                        switch(&mut model, way)?;
                        say(format!("batch {way} {ic} {pos} {round} {:.1} {batch}", read_again(&mut model, chat, pos, batch, a.batches, usize::MAX / 2)?));
                    }
                    // the next answers start from what the chosen way of reading left again
                    switch(&mut model, &a.read)?;
                    if a.batches > 0 && pos >= batch {
                        read_again(&mut model, chat, pos, batch, 1, n - pos)?;
                    }
                }
                start.go_back(&mut model)?;
                switch(&mut model, &a.read)?;
            }
        }
        let speeds: Vec<String> = fifths.iter().map(|f| format!("{:.0}", f.0 as f64 / f.1.max(1e-9))).collect();
        say(format!("read {ic} {n} {:.2} {} | {}", fifths.iter().map(|f| f.1).sum::<f64>(), a.read, speeds.join(" ")));
        if let Some(line) = model.attn.summary() {
            say(format!("work read {ic} {line}"));
        }
        if a.alone {
            say(format!("attn {n} {:.2} {:.2}", attention_alone(&model, n, 1)?, attention_alone(&model, n, batch.min(n))?));
        }

        let start = Start::here(&model)?;
        let mut first: Vec<u32> = Vec::new();
        for round in 1..=a.rounds {
            for (iw, way) in a.ways.iter().enumerate() {
                std::thread::sleep(std::time::Duration::from_secs(a.rest as u64));
                switch(&mut model, way)?;
                let own = answer(&mut model, &start, chat[n], a.n_gen, None)?;
                if iw == 0 && round == 1 {
                    first = own.tokens.clone();
                }
                if let (1, Some(line)) = (round, model.attn.summary()) {
                    say(format!("work {way} {ic} {line}"));
                }
                let same = if own.tokens == first {
                    first.len()
                } else {
                    let along = answer(&mut model, &start, chat[n], a.n_gen, Some(&first))?;
                    along.tokens.iter().zip(&first).filter(|(x, y)| x == y).count()
                };
                let ids: Vec<String> = own.tokens.iter().map(u32::to_string).collect();
                say(format!("{way} {ic} {} {:.2} {same} {} | {}", n + 1, median(&own.ms), first.len(), ids.join(" ")));
                if a.text && round == 1 {
                    let words = own.tokens.strip_suffix(own.tokens.last().filter(|t| model.tokenizer.is_stop(**t)).map_or(&[][..], std::slice::from_ref));
                    say(format!("text {way} {ic} {}", quoted(&model.tokenizer.decode(words.unwrap_or(&own.tokens)))));
                }
            }
        }
        for round in 1..=a.rounds {
            for way in a.ways.iter().filter(|_| a.batches > 0 && n >= batch) {
                std::thread::sleep(std::time::Duration::from_secs(a.rest as u64));
                switch(&mut model, way)?;
                say(format!("batch {way} {ic} {n} {round} {:.1} {batch}", read_again(&mut model, chat, n, batch, a.batches, usize::MAX / 2)?));
            }
        }
    }
    Ok(())
}
