//! Tests that need a card. Reference: the same sums in double precision, in plain loops.

use std::sync::{Mutex, MutexGuard, OnceLock};

use super::blocks::{Pick, W, draw};
use super::card::{Card, Job, Lists, Shape};
use super::read::Entry;
use crate::cuda::{CudaContext, GpuBuf};
use crate::gpu_ops::GpuKernels;
use crate::quant::{f16_to_f32, f32_slice_to_f16_fast};

struct Rng(u32);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        (self.0 >> 8) as f32 * (1.0 / 16777216.0)
    }

    fn normal(&mut self) -> f32 {
        ((-2.0 * self.unit().max(1e-7).ln()).sqrt()) * (std::f32::consts::TAU * self.unit()).cos()
    }

    fn below(&mut self, n: usize) -> usize {
        (self.unit() * n as f32) as usize % n
    }
}

fn bytes<T>(x: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), size_of_val(x)) }
}

fn fetch<T: Clone + Default>(cuda: &CudaContext, b: &GpuBuf, n: usize) -> Vec<T> {
    let mut v = vec![T::default(); n];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast(), n * size_of::<T>()) }, b.ptr).unwrap();
    v
}

/// Made-up keys and values, and queries that each look for a few of the keys.
struct Memory {
    s: Shape,
    scale: f32,
    k: Vec<f32>,
    v: Vec<f32>,
    gk: GpuBuf,
    gv: GpuBuf,
}

impl Memory {
    fn new(cuda: &CudaContext, s: Shape, rng: &mut Rng) -> Self {
        let n = s.max_seq * s.n_kv * s.head_dim;
        let make = |rng: &mut Rng, plus: f32| {
            let x: Vec<f32> = (0..n).map(|_| rng.normal() + plus).collect();
            let mut h = vec![0u16; n];
            f32_slice_to_f16_fast(&x, &mut h);
            (h.iter().map(|&h| f16_to_f32(h)).collect::<Vec<f32>>(), GpuBuf::from_bytes(cuda, bytes(&h)).unwrap())
        };
        let ((k, gk), (v, gv)) = (make(rng, 0.0), make(rng, 0.7));
        Self { s, scale: 1.0 / (s.head_dim as f32).sqrt(), k, v, gk, gv }
    }

    /// [token][query head][head_dim]
    fn queries(&self, pos: usize, batch: usize, rng: &mut Rng) -> Vec<f32> {
        let (s, d) = (&self.s, self.s.head_dim);
        let mut q = Vec::new();
        for t in 0..batch {
            for h in 0..s.n_heads {
                let mut x: Vec<f32> = (0..d).map(|_| rng.normal() * 0.5).collect();
                for _ in 0..2 {
                    let at = (rng.below(pos + t + 1) * s.n_kv + h / s.group()) * d;
                    let much = 0.4 + rng.unit();
                    x.iter_mut().zip(&self.k[at..]).for_each(|(x, k)| *x += much * k);
                }
                q.extend(x);
            }
        }
        q
    }

    /// The result for one query, and the share of the attention that each entry of the list got.
    fn exact(&self, q: &[f32], kh: usize, last: usize, list: &[Entry]) -> (Vec<f64>, Vec<f64>) {
        let (s, d) = (&self.s, self.s.head_dim);
        let row = |x: &'_ [f32], c: usize| x[(c * s.n_kv + kh) * d..][..d].iter().map(|&x| x as f64).collect::<Vec<f64>>();
        let mut scores = Vec::new();
        for (i, e) in list.iter().enumerate() {
            for c in (e.block as usize * W..(e.block as usize + 1) * W).filter(|&c| c <= last) {
                scores.push((i, c, row(&self.k, c).iter().zip(q).map(|(k, &q)| k * q as f64).sum::<f64>() * self.scale as f64 + e.log_weight as f64));
            }
        }
        let top = scores.iter().map(|x| x.2).fold(f64::MIN, f64::max);
        let sum: f64 = scores.iter().map(|x| (x.2 - top).exp()).sum();
        let (mut out, mut shares) = (vec![0.0; d], vec![0.0; list.len()]);
        for (i, c, score) in scores {
            let w = (score - top).exp() / sum;
            shares[i] += w;
            out.iter_mut().zip(row(&self.v, c)).for_each(|(o, v)| *o += w * v);
        }
        (out, shares)
    }
}

fn error(got: &[f32], want: &[f64]) -> f64 {
    let (a, b) = got.iter().zip(want).fold((0.0, 0.0), |(a, b), (&g, w)| (a + (g as f64 - w).powi(2), b + w * w));
    (a / b).sqrt()
}

fn everything(cells: usize) -> Vec<Entry> {
    (0..cells.div_ceil(W)).map(|b| Entry { block: b as u32, log_weight: 0.0 }).collect()
}

/// One context for all tests here, one test at a time: every context takes a good part of a small card, and none is ever given back.
fn setup() -> (MutexGuard<'static, ()>, &'static CudaContext, &'static GpuKernels) {
    static ONE: Mutex<()> = Mutex::new(());
    static ALL: OnceLock<(CudaContext, GpuKernels)> = OnceLock::new();
    let guard = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let (cuda, kernels) = ALL.get_or_init(|| {
        let cuda = CudaContext::new(0).expect("CUDA init failed");
        let kernels = GpuKernels::load(&cuda).expect("PTX load failed");
        (cuda, kernels)
    });
    cuda.make_current().unwrap();
    (guard, cuda, kernels)
}

/// 1 to 8 query heads per key head, both sizes of heads
fn shapes() -> Vec<Shape> {
    (1..=8).map(|g| Shape { n_layers: 2, n_heads: g * (1 + g % 3), n_kv: 1 + g % 3, head_dim: if g % 2 == 0 { 128 } else { 64 }, max_seq: 2070, max_batch: 40 }).collect()
}

// tl: verifies ferrous-fork/REQ-0002, ferrous-fork/REQ-0004
#[test]
fn shared_reads_match_double_precision_as_well_as_the_original_does() {
    let (_guard, cuda, kernels) = setup();
    let mut rng = Rng(1);
    let (mut worst, mut worst_original) = (0.0f64, 0.0f64);
    for s in shapes() {
        let m = Memory::new(cuda, s, &mut rng);
        let card = Card::new(cuda, s).unwrap();
        // the number of tokens in the memory, counting those of the batch
        for (cells, batch) in [(1, 1), (31, 1), (32, 1), (33, 1), (700, 1), (2070, 1), (16, 16), (40, 16), (1999, 16), (2070, 40), (513, 3)] {
            let pos = cells - batch;
            let q = m.queries(pos, batch, &mut rng);
            let (n, d) = (batch * s.n_heads * s.head_dim, s.head_dim);
            let (gq, out, old, q8, q8_of_out) = (
                GpuBuf::from_f32(cuda, &q).unwrap(),
                GpuBuf::alloc(cuda, n * 4).unwrap(),
                GpuBuf::alloc(cuda, n * 4).unwrap(),
                GpuBuf::alloc(cuda, n / 32 * 40).unwrap(),
                GpuBuf::alloc(cuda, n / 32 * 40).unwrap(),
            );
            let job = |out, out_q8, d_pos, start_pos| Job {
                layer: 1, q: gq.ptr, k: m.gk.ptr, v: m.gv.ptr, out, out_q8, start_pos, d_pos, batch, scale: m.scale, lists: Lists::All,
            };
            card.launch(cuda, &job(out.ptr, 0, 0, pos)).unwrap();
            // the position from the memory of the card, and the result as Q8_1
            let d_pos = GpuBuf::from_bytes(cuda, bytes(&[pos as i32])).unwrap();
            card.launch(cuda, &job(0, q8.ptr, d_pos.ptr, 7)).unwrap();
            kernels.quantize_q8_1(cuda, out.ptr, q8_of_out.ptr, (s.n_heads * d) as i32, batch as i32, cuda.compute_stream).unwrap();
            kernels
                .gqa_attention_f16(cuda, gq.ptr, m.gk.ptr, m.gv.ptr, 0, 0, old.ptr, 0, s.n_heads as i32, s.n_kv as i32, d as i32, pos as i32, 0, 0, m.scale, batch as i32, cuda.compute_stream)
                .unwrap();
            cuda.sync().unwrap();
            assert!(fetch::<u8>(cuda, &q8, n / 32 * 40) == fetch::<u8>(cuda, &q8_of_out, n / 32 * 40), "Q8_1 differs, {s:?}, {cells} cells, {batch} tokens");
            let (out, old) = (fetch::<f32>(cuda, &out, n), fetch::<f32>(cuda, &old, n));
            for (i, q) in q.chunks_exact(d).enumerate() {
                let last = pos + i / s.n_heads;
                let (want, _) = m.exact(q, i % s.n_heads / s.group(), last, &everything(last + 1));
                let (e, e_old) = (error(&out[i * d..][..d], &want), error(&old[i * d..][..d], &want));
                assert!(e < 1e-4, "{e} ({e_old} in the original), {s:?}, {cells} cells, {batch} tokens, row {i}");
                worst = worst.max(e);
                worst_original = worst_original.max(e_old);
            }
        }
    }
    eprintln!("  largest error of shared reads {worst:.1e}, of the original attention {worst_original:.1e}");
    assert!(worst <= 2.0 * worst_original);
}

// tl: verifies ferrous-fork/REQ-0002, ferrous-fork/REQ-0008, ferrous-fork/REQ-0011
#[test]
fn chosen_blocks_match_double_precision_and_are_reported() {
    let (_guard, cuda, _) = setup();
    let mut rng = Rng(2);
    for s in shapes() {
        let m = Memory::new(cuda, s, &mut rng);
        let mut card = Card::new(cuda, s).unwrap();
        let (d, n_lists) = (s.head_dim, s.n_layers * s.n_kv);
        for (pos, want) in [(0, 0.0), (900, 6.0), (2069, 20.0), (2069, f64::INFINITY)] {
            // lists of different lengths for every layer and key head
            let mut lists: Vec<Vec<Entry>> = Vec::new();
            for i in 0..n_lists {
                if want == f64::INFINITY {
                    lists.push(everything(pos + 1));
                    continue;
                }
                let u: Vec<f32> = (0..(pos + 1usize).div_ceil(W)).map(|_| 0.1 + rng.unit()).collect();
                let mut picks: Vec<Pick> = Vec::new();
                draw(&u, want + i as f64, rng.0, &mut picks);
                let newest = Pick { block: (pos / W) as u32, weight: 1.0 };
                if picks.last().unwrap().block != newest.block {
                    picks.push(newest);
                }
                lists.push(picks.iter().map(|p| Entry { block: p.block, log_weight: p.weight.ln() }).collect());
            }
            let n: usize = lists.iter().map(Vec::len).sum();
            {
                let (offs, entries) = card.lists();
                let mut at = 0;
                for (i, l) in lists.iter().enumerate() {
                    offs[i] = at as u32;
                    entries[at..at + l.len()].copy_from_slice(l);
                    at += l.len();
                }
                offs[n_lists] = at as u32;
            }
            card.send_lists(cuda, n_lists, n).unwrap();
            let d_pos = GpuBuf::from_bytes(cuda, bytes(&[pos as i32])).unwrap();
            let mut results = Vec::new();
            for layer in 0..s.n_layers {
                let q = m.queries(pos, 1, &mut rng);
                let (gq, out, all) = (GpuBuf::from_f32(cuda, &q).unwrap(), GpuBuf::alloc(cuda, q.len() * 4).unwrap(), GpuBuf::alloc(cuda, q.len() * 4).unwrap());
                let job = |out, lists| Job { layer, q: gq.ptr, k: m.gk.ptr, v: m.gv.ptr, out, out_q8: 0, start_pos: 0, d_pos: d_pos.ptr, batch: 1, scale: m.scale, lists };
                card.launch(cuda, &job(all.ptr, Lists::All)).unwrap();
                card.launch(cuda, &job(out.ptr, Lists::PerHead)).unwrap();
                cuda.sync().unwrap();
                results.push((q, fetch::<f32>(cuda, &out, s.n_heads * d), fetch::<f32>(cuda, &all, s.n_heads * d)));
            }
            card.launch_report(cuda).unwrap();
            card.fetch_shares(cuda, n).unwrap();
            cuda.sync_stream(cuda.compute_stream).unwrap();
            let mut at = 0;
            for (i, list) in lists.iter().enumerate() {
                let (q, out, all) = &results[i / s.n_kv];
                let mut shares = vec![0.0f64; list.len()];
                for h in (i % s.n_kv) * s.group()..(i % s.n_kv + 1) * s.group() {
                    let (want, w) = m.exact(&q[h * d..][..d], i % s.n_kv, pos, list);
                    let e = error(&out[h * d..][..d], &want);
                    assert!(e < 1e-4, "{e}, {s:?}, position {pos}, head {h}");
                    shares.iter_mut().zip(w).for_each(|(a, b)| *a = a.max(b));
                }
                for (got, want) in card.shares()[at..].iter().zip(&shares) {
                    assert!((*got as f64 - want).abs() < 1e-4 * want.max(1e-3), "{got} reported, {want} expected");
                }
                at += list.len();
                // a list of everything is the exact attention, bit for bit
                assert!(want != f64::INFINITY || out == all);
            }
        }
    }
}

// tl: verifies ferrous-fork/REQ-0012
#[test]
fn a_prompt_can_be_read_with_one_list_per_layer() {
    let (_guard, cuda, _) = setup();
    let mut rng = Rng(3);
    let s = Shape { n_layers: 3, n_heads: 12, n_kv: 2, head_dim: 128, max_seq: 7000, max_batch: 16 };
    let m = Memory::new(cuda, s, &mut rng);
    let mut card = Card::new(cuda, s).unwrap();
    let (cells, batch, d) = (6990, 16, s.head_dim);
    let mut lists = Vec::new();
    {
        let (offs, entries) = card.lists();
        let mut at = 0;
        for l in 0..s.n_layers {
            let mut list = Vec::new();
            super::read::choose(1024, cells, batch, l as u32, &mut list);
            offs[l] = at as u32;
            entries[at..at + list.len()].copy_from_slice(&list);
            at += list.len();
            lists.push(list);
        }
        offs[s.n_layers] = at as u32;
    }
    card.send_lists(cuda, s.n_layers, lists.iter().map(Vec::len).sum()).unwrap();
    let q = m.queries(cells - batch, batch, &mut rng);
    let (gq, out) = (GpuBuf::from_f32(cuda, &q).unwrap(), GpuBuf::alloc(cuda, q.len() * 4).unwrap());
    for (layer, list) in lists.iter().enumerate() {
        let job = Job { layer, q: gq.ptr, k: m.gk.ptr, v: m.gv.ptr, out: out.ptr, out_q8: 0, start_pos: cells - batch, d_pos: 0, batch, scale: m.scale, lists: Lists::PerLayer };
        card.launch(cuda, &job).unwrap();
        cuda.sync().unwrap();
        let out = fetch::<f32>(cuda, &out, q.len());
        for (i, q) in q.chunks_exact(d).enumerate() {
            let (want, _) = m.exact(q, i % s.n_heads / s.group(), cells - batch + i / s.n_heads, list);
            let e = error(&out[i * d..][..d], &want);
            assert!(e < 1e-4, "{e} in layer {layer}, row {i}");
        }
    }
}
