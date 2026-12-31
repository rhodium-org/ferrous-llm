//! The attention of layers that stay with the processor. Every row of keys and values is converted once for all query heads and tokens that use it.
//! What one query adds up is added up in the order of the original `cpu_gqa_attention_head_slice_ex`: scores row by row, the weights of a query one
//! after the other, every column of the values row by row. So with everything read the result is the same to the bit, whatever the number of threads.

use super::blocks::W;
use super::read::Entry;
use crate::quant::{CpuPool, f16_to_f32};

/// The attention of `batch` tokens from `pos` on in one layer.
pub struct CpuJob<'a> {
    /// [token][query head][head_dim], already rotated
    pub q: &'a [f32],
    /// same shape
    pub out: &'a mut [f32],
    /// [position][key head][head_dim], with the rows of these tokens
    pub k: &'a [u16],
    pub v: &'a [u16],
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub pos: usize,
    pub batch: usize,
    pub scale: f32,
}

/// Memory to work in, kept from layer to layer.
#[derive(Default)]
pub struct Room {
    /// [key head][token * group + query head of the group][row of the list]
    scores: Vec<f32>,
    /// [key head][entry] largest share that a query head of the last token gave to the block
    pub shares: Vec<Vec<f32>>,
}

/// up to this many queries are worked on together
const AT_ONCE: usize = 8;
/// largest head
const MAX_DIM: usize = 256;

/// FERROUS_ATTN_SHARED=0 brings back the original loops for comparison.
// tl: implements ferrous-fork/REQ-0005
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FERROUS_ATTN_SHARED").map_or(true, |v| v != "0"))
}

#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("fma")
}

fn convert(x: &[u16], to: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        return unsafe { wide::convert(x, to) };
    }
    x.iter().zip(to).for_each(|(&x, t)| *t = f16_to_f32(x));
}

/// Products of one row with several queries that lie one behind the other.
fn dots(row: &[f32], q: &[f32], n: usize, to: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        return unsafe {
            match n {
                1 => wide::dots::<1>(row, q, to),
                2 => wide::dots::<2>(row, q, to),
                3 => wide::dots::<3>(row, q, to),
                4 => wide::dots::<4>(row, q, to),
                5 => wide::dots::<5>(row, q, to),
                6 => wide::dots::<6>(row, q, to),
                7 => wide::dots::<7>(row, q, to),
                _ => wide::dots::<8>(row, q, to),
            }
        };
    }
    for i in 0..n {
        to[i] = q[i * row.len()..].iter().zip(row).map(|(&a, &b)| a * b).sum();
    }
}

/// o[q][c] += w[q][r] * x[r][c] for 8 columns, `n` queries and the rows one after the other.
/// Safety: `o` has 8 numbers at every `o_step`, `w` has `rows` numbers at every `w_step`, `x` 8 numbers at every `x_step`.
#[allow(clippy::too_many_arguments)]
unsafe fn add_rows(o: *mut f32, o_step: usize, w: *const f32, w_step: usize, x: *const f32, x_step: usize, n: usize, rows: usize) {
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            return match n {
                1 => wide::add_rows::<1>(o, o_step, w, w_step, x, x_step, rows),
                2 => wide::add_rows::<2>(o, o_step, w, w_step, x, x_step, rows),
                3 => wide::add_rows::<3>(o, o_step, w, w_step, x, x_step, rows),
                4 => wide::add_rows::<4>(o, o_step, w, w_step, x, x_step, rows),
                5 => wide::add_rows::<5>(o, o_step, w, w_step, x, x_step, rows),
                6 => wide::add_rows::<6>(o, o_step, w, w_step, x, x_step, rows),
                7 => wide::add_rows::<7>(o, o_step, w, w_step, x, x_step, rows),
                _ => wide::add_rows::<8>(o, o_step, w, w_step, x, x_step, rows),
            };
        }
        for i in 0..n {
            for r in 0..rows {
                for c in 0..8 {
                    *o.add(i * o_step + c) += *w.add(i * w_step + r) * *x.add(r * x_step + c);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,f16c,fma")]
    pub unsafe fn convert(x: &[u16], to: &mut [f32]) {
        let n = x.len().min(to.len());
        let whole = n / 8 * 8;
        for i in (0..whole).step_by(8) {
            unsafe { _mm256_storeu_ps(to.as_mut_ptr().add(i), _mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr().add(i).cast()))) };
        }
        for i in whole..n {
            to[i] = super::f16_to_f32(x[i]);
        }
    }

    /// The additions of each product are those of `dot_f32_f16_avx2` in quant.rs, only that several run side by side.
    #[target_feature(enable = "avx2,f16c,fma")]
    pub unsafe fn dots<const N: usize>(row: &[f32], q: &[f32], to: &mut [f32]) {
        let d = row.len();
        debug_assert!(q.len() >= N * d && to.len() >= N);
        let whole = d / 8 * 8;
        unsafe {
            let mut acc = [_mm256_setzero_ps(); N];
            for i in (0..whole).step_by(8) {
                let k = _mm256_loadu_ps(row.as_ptr().add(i));
                for (h, a) in acc.iter_mut().enumerate() {
                    *a = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(h * d + i)), k, *a);
                }
            }
            for (h, a) in acc.iter().enumerate() {
                let s = _mm_add_ps(_mm256_castps256_ps128(*a), _mm256_extractf128_ps::<1>(*a));
                let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                let mut sum = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps::<1>(s, s)));
                for i in whole..d {
                    sum += q[h * d + i] * row[i];
                }
                to[h] = sum;
            }
        }
    }

    #[target_feature(enable = "avx2,f16c,fma")]
    pub unsafe fn add_rows<const N: usize>(o: *mut f32, o_step: usize, w: *const f32, w_step: usize, x: *const f32, x_step: usize, rows: usize) {
        unsafe {
            let mut acc: [__m256; N] = std::array::from_fn(|h| _mm256_loadu_ps(o.add(h * o_step)));
            for r in 0..rows {
                let v = _mm256_loadu_ps(x.add(r * x_step));
                for (h, a) in acc.iter_mut().enumerate() {
                    *a = _mm256_fmadd_ps(_mm256_broadcast_ss(&*w.add(h * w_step + r)), v, *a);
                }
            }
            for (h, a) in acc.iter().enumerate() {
                _mm256_storeu_ps(o.add(h * o_step), *a);
            }
        }
    }
}

/// `lists`: the blocks that each key head reads, in order, with the newest one, which holds these tokens, at the end.
/// The heads must have a multiple of 8 values.
// tl: implements ferrous-fork/REQ-0002, ferrous-fork/REQ-0004, ferrous-fork/REQ-0014
pub fn attend(pool: &CpuPool, j: CpuJob, lists: &[&[Entry]], room: &mut Room) {
    let (d, n_kv, group) = (j.head_dim, j.n_kv, j.n_heads / j.n_kv);
    debug_assert!(d % 8 == 0 && d <= MAX_DIM && lists.len() == n_kv);
    let end = j.pos + j.batch;
    // rows of a list: all of its blocks are full but the newest
    let rows: Vec<usize> = lists.iter().map(|l| (l.len() - 1) * W + (end - l.last().unwrap().block as usize * W)).collect();
    let step = rows.iter().max().unwrap().next_multiple_of(16);
    let queries = j.batch * group; // of one key head
    // query i of key head h is that of token i / group, and lies there in q and out
    let at = |h: usize, i: usize| ((i / group) * j.n_heads + h * group + i % group) * d;
    let need = n_kv * queries * step;
    if room.scores.len() < need {
        room.scores.resize(need, 0.0);
    }
    let scores = room.scores.as_mut_ptr() as usize;
    let line = |h: usize, i: usize| scores + (h * queries + i) * step * 4;

    // 1. scores: the blocks of all lists are split over the threads
    let blocks: usize = lists.iter().map(|l| l.len()).sum();
    pool.parallel_for(|t, threads| {
        let (from, to) = (blocks * t / threads, blocks * (t + 1) / threads);
        let mut first = 0; // number of the first block of this key head
        let mut x = [0.0f32; MAX_DIM];
        let mut s = [0.0f32; AT_ONCE];
        // the queries of a key head lie apart when there are several tokens, so they are put side by side
        let mut side = Vec::new();
        for (h, list) in lists.iter().enumerate() {
            let mine = from.max(first)..to.min(first + list.len());
            if !mine.is_empty() {
                side.clear();
                (0..queries).for_each(|i| side.extend_from_slice(&j.q[at(h, i)..][..d]));
            }
            for b in mine {
                let e = b - first;
                for r in e * W..((e + 1) * W).min(rows[h]) {
                    let c = list[e].block as usize * W + r % W;
                    convert(&j.k[(c * n_kv + h) * d..][..d], &mut x[..d]);
                    for i in (0..queries).step_by(AT_ONCE) {
                        let n = AT_ONCE.min(queries - i);
                        dots(&x[..d], &side[i * d..], n, &mut s);
                        for (g, &s) in s[..n].iter().enumerate() {
                            // every row belongs to one thread
                            unsafe { *((line(h, i + g) as *mut f32).add(r)) = s * j.scale + list[e].log_weight };
                        }
                    }
                }
            }
            first += list.len();
        }
    });

    // 2. weights: every query has one thread. A token does not see the rows of those after it, which are the last ones
    pool.parallel_for(|t, threads| {
        let all = n_kv * queries;
        for hi in all * t / threads..all * (t + 1) / threads {
            let (h, i) = (hi / queries, hi % queries);
            let w = unsafe { std::slice::from_raw_parts_mut(line(h, i) as *mut f32, rows[h]) };
            let (w, later) = w.split_at_mut(rows[h] - (j.batch - 1 - i / group));
            let mut top = f32::NEG_INFINITY;
            for &s in w.iter() {
                if s > top {
                    top = s;
                }
            }
            let mut sum = 0.0f32;
            for s in w.iter_mut() {
                *s = (*s - top).exp();
                sum += *s;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            w.iter_mut().for_each(|s| *s *= inv);
            later.fill(0.0);
        }
    });

    // 3. values: the columns of all key heads are split over the threads, 8 at a time
    let columns = n_kv * d / 8;
    let out = j.out.as_mut_ptr() as usize;
    pool.parallel_for(|t, threads| {
        let (from, to) = (columns * t / threads, columns * (t + 1) / threads);
        let mut x = [0.0f32; W * MAX_DIM];
        for h in from / (d / 8)..to.div_ceil(d / 8) {
            let c0 = from.max(h * d / 8) * 8 - h * d;
            let c1 = to.min((h + 1) * d / 8) * 8 - h * d;
            let n = c1 - c0;
            for i in 0..queries {
                // every column belongs to one thread
                unsafe { std::slice::from_raw_parts_mut((out as *mut f32).add(at(h, i) + c0), n).fill(0.0) };
            }
            for (e, entry) in lists[h].iter().enumerate() {
                let count = W.min(rows[h] - e * W);
                for r in 0..count {
                    let c = entry.block as usize * W + r;
                    convert(&j.v[(c * n_kv + h) * d + c0..][..n], &mut x[r * n..][..n]);
                }
                for i in (0..queries).step_by(group) {
                    for g in (0..group).step_by(AT_ONCE) {
                        for c in (0..n).step_by(8) {
                            unsafe {
                                add_rows(
                                    (out as *mut f32).add(at(h, i + g) + c0 + c), d,
                                    (line(h, i + g) as *const f32).add(e * W), step,
                                    x.as_ptr().add(c), n,
                                    AT_ONCE.min(group - g), count,
                                );
                            }
                        }
                    }
                }
            }
        }
    });

    // how much attention the blocks got from the heads of the last token
    room.shares.resize_with(n_kv, Vec::new);
    for (h, list) in lists.iter().enumerate() {
        let shares = &mut room.shares[h];
        shares.clear();
        shares.resize(list.len(), 0.0);
        if j.batch > 1 {
            continue;
        }
        for i in 0..group {
            let w = unsafe { std::slice::from_raw_parts(line(h, i) as *const f32, rows[h]) };
            shares.iter_mut().zip(w.chunks(W)).for_each(|(s, w)| *s = s.max(w.iter().sum()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::cpu_gqa_attention_head_slice_ex;
    use crate::quant::f32_slice_to_f16_fast;

    fn numbers(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        let mut unit = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 * (1.0 / 16777216.0)
        };
        (0..n).map(|_| (unit() + unit() + unit() - 1.5) * 2.0).collect()
    }

    fn halves(n: usize, seed: u32) -> Vec<u16> {
        let mut h = vec![0; n];
        f32_slice_to_f16_fast(&numbers(n, seed), &mut h);
        h
    }

    fn everything(cells: usize) -> Vec<Entry> {
        (0..cells.div_ceil(W)).map(|b| Entry { block: b as u32, log_weight: 0.0 }).collect()
    }

    // tl: verifies ferrous-fork/REQ-0002, ferrous-fork/REQ-0004, ferrous-fork/REQ-0010
    #[test]
    fn shared_reads_on_the_processor_give_the_bits_of_the_original() {
        let mut room = Room::default();
        for (n_heads, n_kv, d) in [(12, 2, 128), (4, 4, 64), (9, 3, 64), (28, 4, 128), (10, 1, 32), (8, 1, 256)] {
            let max = 1000;
            let (k, v) = (halves(max * n_kv * d, 5), halves(max * n_kv * d, 6));
            for (pos, batch) in [(0, 1), (31, 1), (32, 1), (999, 1), (0, 16), (500, 16), (700, 5)] {
                let q = numbers(batch * n_heads * d, 7 + pos as u32);
                let (scale, mut want, mut tmp) = (1.0 / (d as f32).sqrt(), vec![0.0f32; q.len()], vec![0.0f32; max]);
                for (i, (q, o)) in q.chunks_exact(d).zip(want.chunks_exact_mut(d)).enumerate() {
                    let last = pos + i / n_heads;
                    cpu_gqa_attention_head_slice_ex(q, &k, &v, n_kv, i % n_heads / (n_heads / n_kv), d, 0, last, scale, 0.0, o, &mut tmp[..last + 1]);
                }
                let list = everything(pos + batch);
                for threads in [1, 3, 8] {
                    let mut out = vec![7.0f32; q.len()];
                    let j = CpuJob { q: &q, out: &mut out, k: &k, v: &v, n_heads, n_kv, head_dim: d, pos, batch, scale };
                    attend(&CpuPool::new(threads), j, &vec![list.as_slice(); n_kv], &mut room);
                    assert!(out == want, "{n_heads} heads on {n_kv}, {d} values, {batch} tokens from {pos}, {threads} threads");
                }
            }
        }
    }

    // tl: verifies ferrous-fork/REQ-0002, ferrous-fork/REQ-0008, ferrous-fork/REQ-0014
    #[test]
    fn chosen_blocks_on_the_processor_match_double_precision() {
        let (n_heads, n_kv, d, cells) = (12, 2, 128, 3000);
        let (k, v) = (halves(cells * n_kv * d, 8), halves(cells * n_kv * d, 9));
        let (pool, mut room, scale) = (CpuPool::new(4), Room::default(), 1.0 / (d as f32).sqrt());
        for batch in [1, 16] {
            let q = numbers(batch * n_heads * d, 10);
            // another choice for each key head, the newest blocks in both
            let lists: Vec<Vec<Entry>> = (0..n_kv)
                .map(|h| (0..94).filter(|b| b % (3 + h) == 0 || *b >= 92).map(|b| Entry { block: b as u32, log_weight: if b % 4 == 1 { 1.5 } else { 0.0 } }).collect())
                .collect();
            let mut out = vec![0.0f32; q.len()];
            let j = CpuJob { q: &q, out: &mut out, k: &k, v: &v, n_heads, n_kv, head_dim: d, pos: cells - batch, batch, scale };
            attend(&pool, j, &lists.iter().map(Vec::as_slice).collect::<Vec<_>>(), &mut room);
            let mut shares: Vec<Vec<f64>> = lists.iter().map(|l| vec![0.0; l.len()]).collect();
            for (i, (q, o)) in q.chunks_exact(d).zip(out.chunks_exact(d)).enumerate() {
                let (h, last) = (i % n_heads / (n_heads / n_kv), cells - batch + i / n_heads);
                let val = |x: &[u16], c: usize, a: usize| f16_to_f32(x[(c * n_kv + h) * d + a]) as f64;
                let mut w = Vec::new();
                for (e, l) in lists[h].iter().enumerate() {
                    for c in (l.block as usize * W..(l.block as usize + 1) * W).filter(|&c| c <= last) {
                        w.push((e, c, ((0..d).map(|a| q[a] as f64 * val(&k, c, a)).sum::<f64>() * scale as f64 + l.log_weight as f64).exp()));
                    }
                }
                let sum: f64 = w.iter().map(|w| w.2).sum();
                let mut got = vec![0.0; lists[h].len()];
                w.iter().for_each(|w| got[w.0] += w.2 / sum);
                shares[h].iter_mut().zip(got).for_each(|(a, b)| *a = a.max(b));
                let (mut x, mut y) = (0.0, 0.0);
                for a in 0..d {
                    let want: f64 = w.iter().map(|w| w.2 / sum * val(&v, w.1, a)).sum();
                    x += (o[a] as f64 - want).powi(2);
                    y += want * want;
                }
                assert!((x / y).sqrt() < 1e-4, "row {i}: {}", (x / y).sqrt());
            }
            if batch == 1 {
                for (got, want) in room.shares.iter().flatten().zip(shares.iter().flatten()) {
                    assert!((*got as f64 - want).abs() < 1e-4, "{got} reported, {want} expected");
                }
            }
        }
    }
}
