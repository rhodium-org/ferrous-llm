//! `ferrous-llm attnbench [TOKENS...]`: the attention of all layers and nothing else, on made-up keys and values, the original beside ours. Sizes of
//! Qwen2.5-1.5B unless LAYERS, HEADS, KV or DIM say otherwise. Prints for every length and way the median, the tenth percentile and the smallest time
//! in ms: on a card that others use too, the last ones are closer to the truth.
//! `attnbench --processor THREADS [TOKENS...]`: the same for one layer on the processor. This needs no card.
//! With --exact at the end only the ways that read everything, the original and shared reads.
// tl: implements ferrous-fork/REQ-0019

use std::time::Instant;

use super::blocks::W;
use super::card::{Card, Job, Lists, Shape};
use super::cpu::{CpuJob, Room, attend};
use super::read::{self, Entry};
use crate::cuda::{CudaContext, GpuBuf};
use crate::gpu_ops::GpuKernels;
use crate::model::cpu_gqa_attention_head_slice_ex;
use crate::quant::{CpuPool, f32_slice_to_f16_fast};

const BATCH: usize = 16;

fn numbers(args: &[String]) -> Result<Vec<usize>, String> {
    let n: Vec<usize> = args.iter().map(|a| a.parse().map_err(|_| format!("not a number: {a}"))).collect::<Result<_, _>>()?;
    Ok(if n.is_empty() { vec![1000, 6000, 30000] } else { n })
}

fn size(name: &str, usual: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(usual)
}

/// median, tenth percentile and smallest time in ms, without the first two
fn time(mut pass: impl FnMut() -> Result<(), String>) -> Result<String, String> {
    let (begin, mut ms) = (Instant::now(), Vec::new());
    while ms.len() < 6 || (ms.len() < 300 && begin.elapsed().as_secs_f64() < 1.5) {
        let t = Instant::now();
        pass()?;
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    ms.drain(..2);
    ms.sort_by(f64::total_cmp);
    Ok(format!("{:8.3} {:8.3} {:8.3}", ms[ms.len() / 2], ms[ms.len() / 10], ms[0]))
}

fn on_processor(threads: usize, lengths: &[usize], exact: bool) -> Result<(), String> {
    let (heads, n_kv, d) = (size("HEADS", 12), size("KV", 2), size("DIM", 128));
    let (cell, most, scale, pool) = (n_kv * d, *lengths.iter().max().unwrap(), 1.0 / (d as f32).sqrt(), CpuPool::new(threads));
    let mut state = 1u32;
    let mut unit = move || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 * (1.0 / 16777216.0)
    };
    let mut half = |n: usize| {
        let x: Vec<f32> = (0..n).map(|_| (unit() + unit() + unit() - 1.5) * 2.0).collect();
        let mut h = vec![0u16; n];
        f32_slice_to_f16_fast(&x, &mut h);
        (x, h)
    };
    let ((_, k), (_, v), (q, _)) = (half(most * cell), half(most * cell), half(BATCH * heads * d));
    println!("one layer on the processor, {threads} threads, {heads} query heads on {n_kv} key heads, {d} values each");
    for &n in lengths {
        for batch in [1, BATCH] {
            let (pos, rows) = (n - batch, batch * heads);
            let mut out = vec![0.0f32; rows * d];
            let to = out.as_mut_ptr() as usize;
            // split over the threads as in execute_cpu_dense_range
            let original = time(|| {
                pool.parallel_for(|t, threads| {
                    let (chunk, mut tmp) = (rows.div_ceil(threads), vec![0.0f32; n]);
                    for i in t * chunk..((t + 1) * chunk).min(rows) {
                        let last = pos + i / heads;
                        let o = unsafe { std::slice::from_raw_parts_mut((to as *mut f32).add(i * d), d) };
                        cpu_gqa_attention_head_slice_ex(&q[i * d..][..d], &k, &v, n_kv, i % heads / (heads / n_kv), d, 0, last, scale, 0.0, o, &mut tmp[..last + 1]);
                    }
                });
                Ok(())
            })?;
            println!("{n:6} tokens before, {batch:2} at once  original      {original}");
            let mut room = Room::default();
            for (name, every) in [("shared", 1), ("blocks 25.0%", 4), ("blocks 12.5%", 8)] {
                let last = (n - 1) / W;
                let list: Vec<Entry> = (0..=last).filter(|b| b % every == 0 || b + 1 >= last).map(|b| Entry { block: b as u32, log_weight: 0.0 }).collect();
                if every > 1 && (batch > 1 || exact) {
                    continue;
                }
                let t = time(|| {
                    let j = CpuJob { q: &q[..rows * d], out: &mut out, k: &k, v: &v, n_heads: heads, n_kv, head_dim: d, pos, batch, scale };
                    attend(&pool, j, &vec![list.as_slice(); n_kv], &mut room);
                    Ok(())
                })?;
                println!("{n:6} tokens before, {batch:2} at once  {name:12}  {t}");
            }
        }
    }
    Ok(())
}

pub fn run(args: &[String]) -> Result<(), String> {
    let (exact, args) = match args.split_last() {
        Some((last, others)) if last == "--exact" => (true, others),
        _ => (false, args),
    };
    if args.first().is_some_and(|a| a == "--processor") {
        let threads = args.get(1).and_then(|a| a.parse().ok()).ok_or("--processor needs the number of threads")?;
        return on_processor(threads, &numbers(&args[2..])?, exact);
    }
    let lengths = numbers(args)?;
    let max_seq = lengths.iter().max().unwrap().next_multiple_of(W) + W;
    let s = Shape { n_layers: size("LAYERS", 28), n_heads: size("HEADS", 12), n_kv: size("KV", 2), head_dim: size("DIM", 128), max_seq, max_batch: BATCH };
    let ctx = CudaContext::new(0)?;
    let (kernels, mut card, stream) = (GpuKernels::load(&ctx)?, Card::new(&ctx, s)?, ctx.compute_stream);
    card.make_room_for_lists(&ctx)?;
    let mut state = 1u32;
    let mut unit = move || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 * (1.0 / 16777216.0)
    };
    // one stretch of numbers for all layers, every layer has a copy of its own as in a model
    let cell = s.n_kv * s.head_dim;
    let part: Vec<f32> = (0..4096 * cell).map(|_| (unit() + unit() + unit() - 1.5) * 2.0).collect();
    let mut half = vec![0u16; part.len()];
    f32_slice_to_f16_fast(&part, &mut half);
    let raw = unsafe { std::slice::from_raw_parts(half.as_ptr().cast::<u8>(), half.len() * 2) };
    let mut memory = Vec::new();
    for _ in 0..2 * s.n_layers {
        let b = GpuBuf::alloc(&ctx, max_seq * cell * 2)?;
        for at in (0..b.bytes).step_by(raw.len()) {
            ctx.h2d(b.ptr + at as u64, &raw[..raw.len().min(b.bytes - at)])?;
        }
        memory.push(b);
    }
    let q: Vec<f32> = (0..BATCH * s.n_heads * s.head_dim).map(|_| (unit() + unit() + unit() - 1.5) * 2.0).collect();
    let (q, out, scale) = (GpuBuf::from_f32(&ctx, &q)?, GpuBuf::alloc(&ctx, q.len() * 4)?, 1.0 / (s.head_dim as f32).sqrt());
    println!("{} | {} layers, {} query heads on {} key heads, {} values each", ctx.device_name, s.n_layers, s.n_heads, s.n_kv, s.head_dim);

    for &n in &lengths {
        for (batch, share) in [(1, None), (1, Some(1.0)), (1, Some(0.25)), (1, Some(0.125)), (BATCH, None), (BATCH, Some(0.0))] {
            for original in [true, false] {
                if share.is_some() && (original || exact) {
                    continue;
                }
                // the lists: spread over the text at random, or those for a long prompt
                let (mut n_lists, mut entries, mut lists) = (0, Vec::new(), Lists::All);
                if let Some(share) = share {
                    let (per_layer, blocks) = (if batch == 1 { s.n_kv } else { 1 }, n.div_ceil(W));
                    if batch > 1 && !read::applies(1024, n, batch, n) {
                        continue;
                    }
                    lists = if batch == 1 { Lists::PerHead } else { Lists::PerLayer };
                    n_lists = s.n_layers * per_layer;
                    let mut starts = Vec::new();
                    for i in 0..n_lists {
                        starts.push(entries.len() as u32);
                        if batch == 1 {
                            entries.extend((0..blocks).filter(|&b| share >= 1.0 || b + 1 == blocks || unit() < share).map(|b| Entry { block: b as u32, log_weight: 0.0 }));
                        } else {
                            let mut l = Vec::new();
                            read::choose(1024, f32::INFINITY, n, batch, i as u32, &[], &mut l);
                            entries.extend(l);
                        }
                    }
                    let (to, e) = card.lists();
                    to[..n_lists].copy_from_slice(&starts);
                    to[n_lists] = entries.len() as u32;
                    e[..entries.len()].copy_from_slice(&entries);
                }
                let pass = || -> Result<(), String> {
                    for l in 0..s.n_layers {
                        let (k, v) = (memory[2 * l].ptr, memory[2 * l + 1].ptr);
                        if original {
                            kernels.gqa_attention_f16(&ctx, q.ptr, k, v, 0, 0, out.ptr, 0, s.n_heads as i32, s.n_kv as i32, s.head_dim as i32, (n - batch) as i32, 0, 0, scale, batch as i32, stream)?;
                        } else {
                            card.launch(&ctx, &Job { layer: l, q: q.ptr, k, v, out: out.ptr, out_q8: 0, start_pos: n - batch, d_pos: 0, batch, scale }, lists)?;
                        }
                    }
                    if lists == Lists::PerHead { card.launch_report(&ctx) } else { Ok(()) }
                };
                // a new token runs as a recorded graph, a prompt does not
                let graph = if batch == 1 {
                    ctx.sync_stream(stream)?;
                    ctx.stream_begin_capture(stream)?;
                    pass()?;
                    Some(ctx.graph_instantiate(ctx.stream_end_capture(stream)?)?)
                } else {
                    None
                };
                let t = time(|| {
                    if n_lists > 0 {
                        card.send_lists(&ctx, n_lists, entries.len())?;
                    }
                    match graph {
                        Some(g) => ctx.graph_launch(g, stream)?,
                        None => pass()?,
                    }
                    if lists == Lists::PerHead {
                        card.fetch_shares(&ctx, entries.len())?;
                    }
                    ctx.sync_stream(stream)
                })?;
                if let Some(g) = graph {
                    ctx.graph_exec_destroy(g);
                }
                let name = match (original, share) {
                    (true, _) => "original".to_string(),
                    (_, None) => "shared".to_string(),
                    (_, Some(x)) if batch == 1 => format!("blocks {:.1}%", 100.0 * x),
                    _ => "far 1024".to_string(),
                };
                println!("{n:6} tokens before, {batch:2} at once  {name:12}  {t}");
            }
        }
    }
    Ok(())
}
