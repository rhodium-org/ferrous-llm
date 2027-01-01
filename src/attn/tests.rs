//! Tests that need a card. Reference: the same sums in double precision, in plain loops.

use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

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
fn setup() -> (MutexGuard<'static, ()>, &'static Arc<CudaContext>, &'static Arc<GpuKernels>) {
    static ONE: Mutex<()> = Mutex::new(());
    static ALL: OnceLock<(Arc<CudaContext>, Arc<GpuKernels>)> = OnceLock::new();
    let guard = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let (cuda, kernels) = ALL.get_or_init(|| {
        let cuda = CudaContext::new(0).expect("CUDA init failed");
        let kernels = GpuKernels::load(&cuda).expect("PTX load failed");
        (Arc::new(cuda), Arc::new(kernels))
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
                layer: 1, q: gq.ptr, k: m.gk.ptr, v: m.gv.ptr, out, out_q8, start_pos, d_pos, batch, scale: m.scale,
            };
            card.launch(cuda, &job(out.ptr, 0, 0, pos), Lists::All).unwrap();
            // the position from the memory of the card, and the result as Q8_1
            let d_pos = GpuBuf::from_bytes(cuda, bytes(&[pos as i32])).unwrap();
            card.launch(cuda, &job(0, q8.ptr, d_pos.ptr, 7), Lists::All).unwrap();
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
        card.make_room_for_lists(cuda).unwrap();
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
                let job = |out| Job { layer, q: gq.ptr, k: m.gk.ptr, v: m.gv.ptr, out, out_q8: 0, start_pos: 0, d_pos: d_pos.ptr, batch: 1, scale: m.scale };
                card.launch(cuda, &job(all.ptr), Lists::All).unwrap();
                card.launch(cuda, &job(out.ptr), Lists::PerHead).unwrap();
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
    card.make_room_for_lists(cuda).unwrap();
    let (cells, batch, d) = (6990, 16, s.head_dim);
    let mut lists = Vec::new();
    {
        let (offs, entries) = card.lists();
        let mut at = 0;
        for l in 0..s.n_layers {
            let mut list = Vec::new();
            super::read::choose(1024, f32::INFINITY, cells, batch, l as u32, &[], &mut list);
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
        let job = Job { layer, q: gq.ptr, k: m.gk.ptr, v: m.gv.ptr, out: out.ptr, out_q8: 0, start_pos: cells - batch, d_pos: 0, batch, scale: m.scale };
        card.launch(cuda, &job, Lists::PerLayer).unwrap();
        cuda.sync().unwrap();
        let out = fetch::<f32>(cuda, &out, q.len());
        for (i, q) in q.chunks_exact(d).enumerate() {
            let (want, _) = m.exact(q, i % s.n_heads / s.group(), cells - batch + i / s.n_heads, list);
            let e = error(&out[i * d..][..d], &want);
            assert!(e < 1e-4, "{e} in layer {layer}, row {i}");
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// Whole models, tiny and with random weights, written to a file for the test

mod model {
    use std::sync::Arc;

    use super::super::{Options, Place};
    use super::{Card, Rng};
    use crate::cuda::CudaContext;
    use crate::gpu_ops::GpuKernels;
    use crate::model::{LayerStorage, LlmModel, LoadOptions};
    use crate::profiler::RunStats;
    use crate::quant::f32_to_f16;
    use crate::sampler::{Sampler, SamplerConfig};
    use crate::spec::{SpecMode, generate};

    const DIM: usize = 256;
    const HEADS: usize = 4;
    const KV: usize = 2;
    const HEAD_DIM: usize = 64;
    const FFN: usize = 512;
    const VOCAB: usize = 300;
    const LAYERS: usize = 4;

    #[derive(Default)]
    struct Gguf {
        meta: Vec<u8>,
        n_meta: u64,
        infos: Vec<u8>,
        n_tensors: u64,
        data: Vec<u8>,
    }

    impl Gguf {
        fn text(to: &mut Vec<u8>, s: &str) {
            to.extend((s.len() as u64).to_le_bytes());
            to.extend(s.as_bytes());
        }

        fn key(&mut self, name: &str, ty: u32) {
            Self::text(&mut self.meta, name);
            self.meta.extend(ty.to_le_bytes());
            self.n_meta += 1;
        }

        fn number(&mut self, name: &str, x: usize) {
            self.key(name, 4);
            self.meta.extend((x as u32).to_le_bytes());
        }

        fn float(&mut self, name: &str, x: f32) {
            self.key(name, 6);
            self.meta.extend(x.to_le_bytes());
        }

        fn string(&mut self, name: &str, x: &str) {
            self.key(name, 8);
            Self::text(&mut self.meta, x);
        }

        /// dims as in the file, the length of a row first. More than one row as Q8_0, everything else as numbers
        fn tensor(&mut self, name: &str, dims: &[usize], x: &[f32]) {
            assert_eq!(x.len(), dims.iter().product::<usize>());
            Self::text(&mut self.infos, name);
            self.infos.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|&d| self.infos.extend((d as u64).to_le_bytes()));
            self.data.resize(self.data.len().next_multiple_of(32), 0);
            self.infos.extend((if dims.len() > 1 { 8u32 } else { 0 }).to_le_bytes());
            self.infos.extend((self.data.len() as u64).to_le_bytes());
            if dims.len() == 1 {
                x.iter().for_each(|x| self.data.extend(x.to_le_bytes()));
            } else {
                for b in x.chunks_exact(32) {
                    let d = b.iter().fold(0.0f32, |m, x| m.max(x.abs())) / 127.0;
                    self.data.extend(f32_to_f16(d).to_le_bytes());
                    self.data.extend(b.iter().map(|x| (x / d).round() as i8 as u8));
                }
            }
            self.n_tensors += 1;
        }

        fn write(self, path: &std::path::Path) {
            let mut f = b"GGUF".to_vec();
            f.extend(3u32.to_le_bytes());
            f.extend(self.n_tensors.to_le_bytes());
            f.extend(self.n_meta.to_le_bytes());
            f.extend(self.meta);
            f.extend(self.infos);
            f.resize(f.len().next_multiple_of(32), 0);
            f.extend(self.data);
            f.resize(f.len().next_multiple_of(4096) + 4096, 0);
            std::fs::write(path, f).unwrap();
        }
    }

    const EXPERTS: usize = 8;

    /// Gemma 3 has sliding windows in five of six layers, Qwen3-MoE has experts, and in LFM2 every other layer has a short convolution instead of
    /// attention. `kv`: key heads
    fn write_model(path: &std::path::Path, arch: &str, layers: usize, kv: usize) {
        let (mut g, mut rng) = (Gguf::default(), Rng(11));
        g.string("general.architecture", arch);
        for (k, x) in [("block_count", layers), ("embedding_length", DIM), ("feed_forward_length", FFN), ("attention.head_count", HEADS), ("attention.key_length", HEAD_DIM), ("context_length", 32768), ("attention.sliding_window", 64)] {
            g.number(&format!("{arch}.{k}"), x);
        }
        let convolution = |l: usize| arch == "lfm2" && l % 2 == 0;
        if arch == "lfm2" {
            g.key("lfm2.attention.head_count_kv", 9);
            g.meta.extend(4u32.to_le_bytes());
            g.meta.extend((layers as u64).to_le_bytes());
            (0..layers).for_each(|l| g.meta.extend((if convolution(l) { 0 } else { kv as u32 }).to_le_bytes()));
        } else {
            g.number(&format!("{arch}.attention.head_count_kv"), kv);
        }
        let moe = arch == "qwen3moe";
        if moe {
            g.number("qwen3moe.expert_count", EXPERTS);
            g.number("qwen3moe.expert_used_count", 2);
            g.number("qwen3moe.expert_feed_forward_length", DIM);
        }
        g.float(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
        g.float(&format!("{arch}.rope.freq_base"), 10000.0);
        g.string("tokenizer.ggml.model", "gpt2");
        g.key("tokenizer.ggml.tokens", 9);
        g.meta.extend(8u32.to_le_bytes());
        g.meta.extend((VOCAB as u64).to_le_bytes());
        (0..VOCAB).for_each(|i| Gguf::text(&mut g.meta, &format!("t{i}")));
        let mut random = |n: usize, size: f32| -> Vec<f32> { (0..n).map(|_| rng.normal() * size).collect() };
        let ones = |n: usize| vec![1.0; n];
        g.tensor("token_embd.weight", &[DIM, VOCAB], &random(DIM * VOCAB, 1.0));
        g.tensor("output_norm.weight", &[DIM], &ones(DIM));
        let small = 1.0 / (DIM as f32).sqrt();
        for l in 0..layers {
            let mut t = |name: &str, dims: &[usize], x: Vec<f32>| g.tensor(&format!("blk.{l}.{name}.weight"), dims, &x);
            if convolution(l) {
                t("shortconv.in_proj", &[DIM, 3 * DIM], random(3 * DIM * DIM, small));
                t("shortconv.conv", &[3 * DIM], random(3 * DIM, 0.6));
                t("shortconv.out_proj", &[DIM, DIM], random(DIM * DIM, small));
            } else {
                // queries and keys large enough that a head looks at some tokens more than at others
                t("attn_q", &[DIM, HEADS * HEAD_DIM], random(DIM * HEADS * HEAD_DIM, 1.8 * small));
                t("attn_k", &[DIM, kv * HEAD_DIM], random(DIM * kv * HEAD_DIM, 1.8 * small));
                t("attn_v", &[DIM, kv * HEAD_DIM], random(DIM * kv * HEAD_DIM, 2.0 * small));
                t("attn_output", &[HEADS * HEAD_DIM, DIM], random(DIM * HEADS * HEAD_DIM, 2.0 * small));
            }
            if moe {
                t("ffn_gate_inp", &[DIM, EXPERTS], random(DIM * EXPERTS, small));
                t("ffn_gate_exps", &[DIM, DIM, EXPERTS], random(DIM * DIM * EXPERTS, small));
                t("ffn_up_exps", &[DIM, DIM, EXPERTS], random(DIM * DIM * EXPERTS, small));
                t("ffn_down_exps", &[DIM, DIM, EXPERTS], random(DIM * DIM * EXPERTS, small));
            } else {
                t("ffn_gate", &[DIM, FFN], random(DIM * FFN, small));
                t("ffn_up", &[DIM, FFN], random(DIM * FFN, small));
                t("ffn_down", &[FFN, DIM], random(DIM * FFN, small));
            }
            t("attn_norm", &[DIM], ones(DIM));
            t("ffn_norm", &[DIM], ones(DIM));
            if arch == "gemma3" {
                t("post_attention_norm", &[DIM], ones(DIM));
                t("post_ffw_norm", &[DIM], ones(DIM));
            }
            if arch != "qwen2" && !convolution(l) {
                t("attn_q_norm", &[HEAD_DIM], ones(HEAD_DIM));
                t("attn_k_norm", &[HEAD_DIM], ones(HEAD_DIM));
            }
        }
        g.write(path);
    }

    fn try_load(cuda: &Arc<CudaContext>, kernels: &Arc<GpuKernels>, arch: &str, layers: usize, kv: usize, opts: LoadOptions) -> Result<LlmModel, String> {
        static FILES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let file = FILES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("ferrous_attn_{}_{file}.gguf", std::process::id()));
        write_model(&path, arch, layers, kv);
        let m = LlmModel::load(&path, cuda.clone(), kernels.clone(), &LoadOptions { max_ctx: 9000, cpu_threads: 4, ..opts });
        std::fs::remove_file(&path).unwrap();
        m
    }

    fn load(cuda: &Arc<CudaContext>, kernels: &Arc<GpuKernels>, arch: &str, layers: usize, opts: LoadOptions) -> LlmModel {
        try_load(cuda, kernels, arch, layers, KV, opts).unwrap()
    }

    fn text(n: usize) -> Vec<u32> {
        let mut rng = Rng(5);
        (0..n).map(|_| rng.below(VOCAB) as u32).collect()
    }

    fn way(m: &mut LlmModel, name: &str) {
        m.set_attention(&Options::named(name).unwrap()).unwrap();
    }

    /// Reads a prompt from the start, returns what comes after it.
    fn read(m: &mut LlmModel, tokens: &[u32]) -> Vec<f32> {
        m.reset_cache().unwrap();
        let (mut stats, batch) = (RunStats::default(), m.scratch.max_batch);
        for (i, c) in tokens.chunks(batch).enumerate() {
            m.attn.follows(tokens.len().saturating_sub((i + 1) * batch));
            m.forward_tokens(c, false, false, &mut stats).unwrap();
        }
        m.logits_row(0).to_vec()
    }

    /// Gives the tokens one by one, as new ones, returns what comes after each.
    fn reply(m: &mut LlmModel, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut stats = RunStats::default();
        tokens.iter().map(|&t| { m.forward_tokens(&[t], true, false, &mut stats).unwrap(); m.logits_row(0).to_vec() }).collect()
    }

    fn error(a: &[f32], b: &[f32]) -> f64 {
        let (x, y) = a.iter().zip(b).fold((0.0, 0.0), |(x, y), (&a, &b)| (x + (a as f64 - b as f64).powi(2), y + (b as f64).powi(2)));
        assert!(x.is_finite() && y > 0.0);
        (x / y).sqrt()
    }

    /// What has to hold wherever the layers are. `same`: shared reads give the bits of the original.
    fn check_replies(m: &mut LlmModel, same: bool) {
        let (prompt, more) = (text(1500), text(1540)[1500..].to_vec());
        let (start, n) = (prompt.len(), more.len());
        way(m, "normal");
        let (after, normal) = (read(m, &prompt), reply(m, &more));

        way(m, "shared");
        let (after_shared, shared) = (read(m, &prompt), reply(m, &more));
        let worst = normal.iter().zip(&shared).map(|(a, b)| error(b, a)).fold(error(&after_shared, &after), f64::max);
        let first = error(&shared[0], &normal[0]);
        // the engine rounds activations to 8 bits, so differences in the last bits of a number may jump: 0.035 seen, against 1 for part of the past
        assert!(if same { worst == 0.0 } else { worst < 0.1 }, "assert: shared reads change the output by up to {worst:.1e}, after the prompt {:.1e}, first token {first:.1e}", error(&after_shared, &after));
        assert!(m.attn.stats.shared == prompt.len().div_ceil(m.scratch.max_batch) + n);
        let room_for_lists = |m: &LlmModel| m.attn.card.as_ref().map(Card::has_room_for_lists);
        assert!(room_for_lists(m) != Some(true));

        // a share of 1 is the same as shared reads, and with less the first token after the prompt still reads everything
        m.rollback_kv(start);
        way(m, "b1");
        assert!(reply(m, &more) == shared && m.attn.stats.full == n && room_for_lists(m) != Some(false));
        way(m, "b0.25");
        m.rollback_kv(start);
        let some = reply(m, &more);
        let part = m.attn.stats.read as f64 / m.attn.stats.all as f64;
        let changed: Vec<String> = some.iter().zip(&shared).take(6).map(|(a, b)| format!("{:.1e}", error(a, b))).collect();
        assert!(some[0] == shared[0] && some[1] != shared[1] && m.attn.stats.full == 1 && part < 0.6, "assert: {part:.2} of the past read, {} in full, changes {changed:?}", m.attn.stats.full);

        // once more, the same; what was remembered is gone after a rollback, to the same or to another place, and after a reset
        m.rollback_kv(start);
        assert!(reply(m, &more) == some && m.attn.stats.full == 2);
        m.rollback_kv(start + 7);
        let again = reply(m, &more[7..]);
        assert!(m.attn.stats.full == 3);
        way(m, "shared");
        m.rollback_kv(start + 7);
        let _ = reply(m, &more[7..8]);
        way(m, "b0.25");
        read(m, &prompt[..700]);
        assert!(m.attn.stats.full == 0);
        reply(m, &more[..5]);
        assert!(m.attn.stats.full == 1 && again.len() == n - 7);

        // the line that shows it
        let line = m.attn.summary().unwrap();
        assert!(line.contains("% of the past read for 5 tokens, 1 of them in full"), "{line}");

        // and without the option everything is as it was, and nothing is said
        way(m, "normal");
        assert!(read(m, &prompt) == after && reply(m, &more) == normal && m.attn.summary().is_none());
    }

    fn check_reading(m: &mut LlmModel) {
        let long = text(7000);
        way(m, "shared");
        let short_all = read(m, &long[..3000]);
        let all = read(m, &long);
        way(m, "shared+far1024");
        // too short to gain anything: everything is read
        assert!(read(m, &long[..3000]) == short_all && m.attn.stats.batches_far == 0);
        let random = read(m, &long);
        assert!(!m.attn.summary().unwrap().contains("words"));
        // what --read-far stands for: the rare words of each batch lead to half of the blocks
        way(m, "shared+far1024+max16+words");
        let far = read(m, &long);
        let s = &m.attn.stats;
        assert!(s.batches_far > 80 && s.batches_far <= (7000 - 5120 - 256) / 16 + 1 && (s.far_read as f64) < 0.45 * s.far_all as f64, "assert: {} of {} batches read {:.2} of the past", s.batches_far, s.batches, s.far_read as f64 / s.far_all as f64);
        // 300 words, so each batch has some that come up in most blocks, and 16 blocks are chosen by them
        assert!(s.by_words == 16 * s.batches_far && m.attn.summary().unwrap().ends_with(&format!("{} blocks by words", s.by_words)));
        assert!(far != all && far != random && random != all && read(m, &long) == far);
    }

    // tl: verifies ferrous-fork/REQ-0001, ferrous-fork/REQ-0002, ferrous-fork/REQ-0006, ferrous-fork/REQ-0009, ferrous-fork/REQ-0010, ferrous-fork/REQ-0011, ferrous-fork/REQ-0015
    #[test]
    fn a_whole_model_on_the_card() {
        let (_guard, cuda, kernels) = super::setup();
        let mut m = load(cuda, kernels, "qwen2", LAYERS, LoadOptions::default());
        assert!(m.gpu_layer_count == LAYERS);
        check_replies(&mut m, false);
        check_reading(&mut m);
    }

    // tl: verifies ferrous-fork/REQ-0001, ferrous-fork/REQ-0002, ferrous-fork/REQ-0009, ferrous-fork/REQ-0010
    #[test]
    fn a_model_with_experts() {
        let (_guard, cuda, kernels) = super::setup();
        let mut m = load(cuda, kernels, "qwen3moe", LAYERS, LoadOptions { ram_cache_mb: 64, ..Default::default() });
        assert!(m.cfg.n_experts == EXPERTS);
        check_replies(&mut m, false);
        check_reading(&mut m);
    }

    // tl: verifies ferrous-fork/REQ-0002, ferrous-fork/REQ-0009
    #[test]
    fn several_guesses_at_once_read_everything() {
        let (_guard, cuda, kernels) = super::setup();
        let mut m = load(cuda, kernels, "qwen2", LAYERS, LoadOptions::default());
        let (prompt, more) = (text(1200), text(1206)[1200..].to_vec());
        let mut rows = Vec::new();
        for name in ["normal", "shared+b0.25+far1024"] {
            way(&mut m, name);
            read(&mut m, &prompt);
            let mut stats = RunStats::default();
            // two tokens one by one, then a batch of guesses as in speculative decoding, then one more
            reply(&mut m, &more[..2]);
            let full = m.attn.stats.full;
            m.rollback_kv(1200);
            assert!(m.forward_tokens(&more[..5], true, false, &mut stats).unwrap().1 == 5);
            rows.push((0..5).map(|i| m.logits_row(i).to_vec()).collect::<Vec<_>>());
            reply(&mut m, &more[5..]);
            assert!(m.attn.stats.full == if name == "normal" { 0 } else { full + 1 });
        }
        let worst = rows[0].iter().zip(&rows[1]).map(|(a, b)| error(b, a)).fold(0.0, f64::max);
        assert!(worst > 0.0 && worst < 0.1, "assert: the output changes by {worst:.1e}");
    }

    // tl: verifies ferrous-fork/REQ-0002, ferrous-fork/REQ-0005, ferrous-fork/REQ-0014
    #[test]
    fn a_whole_model_on_the_processor() {
        let (_guard, cuda, kernels) = super::setup();
        let mut m = load(cuda, kernels, "qwen2", LAYERS, LoadOptions { force_cpu_only: true, ..Default::default() });
        assert!(m.gpu_layer_count == 0);
        check_replies(&mut m, true);
        check_reading(&mut m);
    }

    // tl: verifies ferrous-fork/REQ-0003, ferrous-fork/REQ-0030
    #[test]
    fn a_model_with_short_convolutions() {
        let (_guard, cuda, kernels) = super::setup();
        let mut m = load(cuda, kernels, "lfm2", LAYERS, LoadOptions::default());
        let (prompt, more) = (text(900), text(930)[900..].to_vec());
        let (after, normal) = (read(&mut m, &prompt), reply(&mut m, &more));
        m.set_attention(&Options::standard()).unwrap();
        assert!(m.attn.place == [Place::Original, Place::Card, Place::Original, Place::Card]);
        let (after_shared, shared) = (read(&mut m, &prompt), reply(&mut m, &more));
        let worst = normal.iter().zip(&shared).map(|(a, b)| error(b, a)).fold(error(&after_shared, &after), f64::max);
        assert!(worst > 0.0 && worst < 0.1, "assert: the output changes by {worst:.1e}");
    }

    /// A copy of the model makes guesses for it. On the processor both compute the same bits, so every guess is right. On a card several tokens at once
    /// are rounded in another way than one, and now and then another word becomes the likeliest.
    fn check_guesses(cuda: &Arc<CudaContext>, kernels: &Arc<GpuKernels>, force_cpu_only: bool) {
        let mut models = [5, 1].map(|decode_batch| load(cuda, kernels, "qwen2", LAYERS, LoadOptions { force_cpu_only, decode_batch, ..Default::default() }));
        let [first, second] = &mut models;
        first.set_attention(&Options::standard()).unwrap();
        second.set_attention(&Options::standard().for_guesses()).unwrap();
        first.tokenizer.eot_ids.clear();
        let greedy = SamplerConfig { temperature: 0.0, top_k: 1, top_p: 1.0, repeat_penalty: 1.0, repeat_last_n: 0, seed: 1 };
        let (words, stats) = generate(first, Some(second), &text(900), 60, &mut Sampler::new(greedy), SpecMode::Draft { k: 4 }, |_, _| {}).unwrap();
        let (right, guesses) = (stats.spec_accepted, stats.spec_drafted);
        assert!(words.len() == 60 && stats.spec_steps >= 12 && if force_cpu_only { right == guesses } else { right * 2 > guesses }, "assert: {} words, {right} of {guesses} guesses in {} steps", words.len(), stats.spec_steps);
        // both remember the same, so they answer the same: 0.24 seen when one of them had read only a part
        let end = first.kv.pos.min(second.kv.pos);
        let [a, b] = [first, second].map(|m| { m.rollback_kv(end); reply(m, &[7]).remove(0) });
        let differs = error(&b, &a);
        assert!(end > 900 && differs <= if force_cpu_only { 0.0 } else { 0.1 }, "assert: after {end} tokens the answers differ by {differs:.1e}");
        for m in models {
            let s = &m.attn.stats;
            assert!(s.shared > 60 && s.shared == s.tokens + s.batches);
        }
    }

    // tl: verifies ferrous-fork/REQ-0030
    #[test]
    fn a_second_model_guesses_with_shared_reads() {
        let (_guard, cuda, kernels) = super::setup();
        check_guesses(cuda, kernels, false);
    }

    // tl: verifies ferrous-fork/REQ-0030
    #[test]
    fn a_second_model_guesses_without_a_card() {
        let (cuda, kernels) = no_card();
        check_guesses(&cuda, &kernels, true);
    }

    // tl: verifies ferrous-fork/REQ-0001, ferrous-fork/REQ-0030, ferrous-fork/REQ-0031
    #[test]
    fn the_commands_start_with_shared_reads() {
        let given = |line: &str| crate::parse_args(format!("ferrous-llm {line}").split(' ').map(String::from).collect()).unwrap().attn;
        for command in ["chat", "run", "bench", "profile", "logits"] {
            let (usual, off) = (given(&format!("{command} --model m")), given(&format!("{command} --model m --no-attn-shared")));
            assert!(usual == Options::named("shared").unwrap() && usual.check().is_ok());
            assert!(off == Options::named("original").unwrap() && !off.any() && off.for_guesses() == off);
        }
        let all = given("chat --model m --attn-blocks 0.25 --read-far 4096");
        assert!(all == Options::named("shared+b0.25+far4096+max16+words").unwrap() && all.for_guesses() == Options::standard());
        for more in ["--attn-blocks 0.25", "--read-far 1024"] {
            assert!(given(&format!("chat --model m --no-attn-shared {more}")).check().is_err_and(|e| e.contains("--no-attn-shared")));
        }

        // a model that is told so
        let (cuda, kernels) = no_card();
        let mut m = load(&cuda, &kernels, "qwen2", LAYERS, LoadOptions { force_cpu_only: true, ..Default::default() });
        for (line, want) in [("chat --model m", Some("Attention   : shared reads in 12 of 12 passes")), ("chat --model m --no-attn-shared", None)] {
            m.set_attention(&given(line)).unwrap();
            let prompt = text(7 * m.scratch.max_batch);
            read(&mut m, &prompt);
            reply(&mut m, &text(5));
            assert!(m.attn.summary().as_deref() == want, "{line}: {:?}", m.attn.summary());
        }
    }

    // tl: verifies ferrous-fork/REQ-0032
    #[test]
    fn where_nothing_is_shared_the_original_loops_stay() {
        let (cuda, kernels) = no_card();
        let mut m = try_load(&cuda, &kernels, "qwen2", LAYERS, HEADS, LoadOptions { force_cpu_only: true, ..Default::default() }).unwrap();
        let (prompt, more) = (text(900), text(912)[900..].to_vec());
        way(&mut m, "original");
        let original = (read(&mut m, &prompt), reply(&mut m, &more));
        m.set_attention(&Options::standard()).unwrap();
        assert!((read(&mut m, &prompt), reply(&mut m, &more)) == original);
        // several tokens at once still share what they read
        assert!(m.attn.stats.tokens == more.len() && m.attn.stats.shared == m.attn.stats.batches);
        // and chosen blocks are read by the loops of this fork
        m.rollback_kv(prompt.len());
        way(&mut m, "shared+b1");
        assert!(reply(&mut m, &more) == original.1 && m.attn.stats.full == more.len());
    }

    fn no_card() -> (Arc<CudaContext>, Arc<GpuKernels>) {
        let cuda = Arc::new(CudaContext::without_card());
        let kernels = Arc::new(GpuKernels::load(&cuda).unwrap());
        (cuda, kernels)
    }

    // tl: verifies ferrous-fork/REQ-0002, ferrous-fork/REQ-0009, ferrous-fork/REQ-0010, ferrous-fork/REQ-0028, ferrous-fork/REQ-0029
    #[test]
    fn a_model_without_a_card() {
        let ((cuda, kernels), on_processor) = (no_card(), || LoadOptions { force_cpu_only: true, ..Default::default() });
        let mut m = load(&cuda, &kernels, "qwen2", LAYERS, on_processor());
        assert!(!cuda.has_card() && m.gpu_layer_count == 0);
        check_replies(&mut m, true);
        check_reading(&mut m);

        // the loops of the original engine give the same bits, in a prompt and in a reply, and guesses in one batch are answered one by one
        let (prompt, more) = (text(1100), text(1112)[1100..].to_vec());
        let mut seen = Vec::new();
        for name in ["normal", "original"] {
            way(&mut m, name);
            assert!(m.attn.takes_processor(HEADS / KV, 1) == (name == "normal"));
            seen.push((read(&mut m, &prompt), reply(&mut m, &more)));
            m.rollback_kv(prompt.len());
            let mut stats = RunStats::default();
            let (best, rows) = m.forward_tokens(&more[..4], true, true, &mut stats).unwrap();
            assert!(rows == 4 && best == Some(m.argmax_row(0)));
            for i in 0..4 {
                let likeliest = seen[0].1[i].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                assert!(m.argmax_row(i) == likeliest as u32 && error(m.logits_row(i), &seen[0].1[i]) < 0.1);
            }
        }
        assert!(seen[0] == seen[1]);

        // a model in which no layer can take part computes as before and says that nothing was at work
        let mut m = load(&cuda, &kernels, "gemma3", 3, on_processor());
        let normal = (read(&mut m, &prompt), reply(&mut m, &more));
        way(&mut m, "shared+b0.25+far1024");
        assert!((read(&mut m, &prompt), reply(&mut m, &more)) == normal && m.attn.summary().unwrap().contains("no layer"));

        // what needs the card says so
        let why = |arch, opts| try_load(&cuda, &kernels, arch, LAYERS, KV, opts).err().unwrap();
        assert!(why("qwen3moe", on_processor()).contains("experts") && why("qwen2", LoadOptions::default()).contains("--cpu-only"));
        assert!(cuda.stream_begin_capture(cuda.compute_stream).is_err());
    }

    // tl: verifies ferrous-fork/REQ-0037
    #[test]
    fn a_batch_that_the_processor_cannot_read_is_refused() {
        let (cuda, kernels) = no_card();
        let batch = |max_batch| try_load(&cuda, &kernels, "qwen2", LAYERS, KV, LoadOptions { force_cpu_only: true, max_batch, ..Default::default() });
        assert!(batch(16).is_ok());
        let why = batch(32).err().unwrap();
        assert!(["--max-batch", &format!("{LAYERS} of {LAYERS} layers"), "at most 16", "not 32"].iter().all(|s| why.contains(s)), "assert: {why}");
    }

    // tl: verifies ferrous-fork/REQ-0028
    #[test]
    fn without_a_card_the_last_step_is_the_same() {
        let (_guard, cuda, kernels) = super::setup();
        let (own_cuda, own_kernels) = no_card();
        let (prompt, more) = (text(600), text(620)[600..].to_vec());
        for arch in ["qwen2", "gemma3"] {
            let opts = || LoadOptions { force_cpu_only: true, ..Default::default() };
            let (mut a, mut b) = (load(cuda, kernels, arch, LAYERS, opts()), load(&own_cuda, &own_kernels, arch, LAYERS, opts()));
            let (x, y) = ((read(&mut a, &prompt), reply(&mut a, &more)), (read(&mut b, &prompt), reply(&mut b, &more)));
            let worst = x.1.iter().zip(&y.1).map(|(x, y)| error(y, x)).fold(error(&y.0, &x.0), f64::max);
            // the layers are the same to the bit, so only the rounding of the last step is left
            assert!(worst < 0.001, "assert: {arch}: the output differs by {worst:.1e}");
            let mut stats = RunStats::default();
            let next = [&mut a, &mut b].map(|m| m.forward_tokens(&more[..1], true, true, &mut stats).unwrap().0);
            assert!(next[0] == next[1] && next[0].is_some());
        }
    }

    // tl: verifies ferrous-fork/REQ-0014
    #[test]
    fn a_model_split_between_card_and_processor() {
        let (_guard, cuda, kernels) = super::setup();
        // the smallest memory that takes some of the layers
        for mb in 1..200 {
            let mut m = load(cuda, kernels, "qwen2", LAYERS, LoadOptions { vram_budget_mb: mb, ..Default::default() });
            if m.gpu_layer_count == 0 {
                continue;
            }
            assert!(m.gpu_layer_count < LAYERS && m.layers.iter().any(|l| matches!(l, LayerStorage::CpuTiered(_))));
            check_replies(&mut m, false);
            check_reading(&mut m);
            assert!(m.attn.place.contains(&Place::Card) && m.attn.place.contains(&Place::Processor));
            return;
        }
        panic!("no split found");
    }

    // tl: verifies ferrous-fork/REQ-0003
    #[test]
    fn layers_with_a_sliding_window_keep_the_normal_attention() {
        let (_guard, cuda, kernels) = super::setup();
        let mut m = load(cuda, kernels, "gemma3", 7, LoadOptions::default());
        let (prompt, more) = (text(900), text(910)[900..].to_vec());
        let (_, normal) = (read(&mut m, &prompt), reply(&mut m, &more));
        way(&mut m, "shared+b1");
        assert!(m.attn.place.iter().filter(|&&p| p == Place::Original).count() == 6 && m.attn.place[5] == Place::Card);
        read(&mut m, &prompt);
        let some = reply(&mut m, &more);
        let worst = normal.iter().zip(&some).map(|(a, b)| error(b, a)).fold(0.0, f64::max);
        assert!(worst < 0.1, "assert: the output changes by {worst:.1e}");
    }

    // tl: verifies ferrous-fork/REQ-0001, ferrous-fork/REQ-0003
    #[test]
    fn options_say_what_is_wrong_with_them() {
        assert!(!Options::default().any() && Options::named("normal").unwrap() == Options::default());
        let o = Options::named("shared+b0.25+far1024").unwrap();
        assert!(o.shared && o.blocks == Some(0.25) && o.read_far == Some(1024));
        assert!(Options::named("far1024+max16").unwrap().read_limit == Some(16.0) && !Options::named("original").unwrap().any());
        for bad in ["b0", "b1.5", "bx", "far", "fast", "", "max16", "words", "far1024+max0", "original+shared"] {
            assert!(Options::named(bad).is_err(), "{bad}");
        }
    }
}
