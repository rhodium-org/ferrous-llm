//! Which blocks of the past a new token reads. The same rules, constants and random draws as `src/llama-attn-blocks.cpp` of the fork
//! rhodium-org/llama.cpp, written anew: for the same input and seed both choose the same. The first block, the newest tokens and every block that
//! lately held at least 5% of a head's attention, with the block after it, are certain. The others are drawn at random, likelier the more attention
//! they held, and count one over their probability, which keeps the expected sums those of the full attention.

/// tokens per block
pub const W: usize = 32;
/// newest tokens, always read
const N_NEWEST: usize = 32;
/// below this many old blocks everything is read
pub const N_MIN: usize = 8;
/// how much of the attention a block once had is remembered from token to token
pub const KEEP: f32 = 0.8;
/// a block with this share of a head's attention is read for certain
const SURE: f32 = 0.05;
/// chance of blocks without attention, in units of an even spread
const FLOOR: f32 = 0.3;
const CERTAIN: f32 = 1e6;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pick {
    pub block: u32,
    /// one over the probability of having been drawn
    pub weight: f32,
}

/// Blocks before the newest tokens.
pub fn n_old(n_cells: usize) -> usize {
    n_cells.saturating_sub(N_NEWEST) / W
}

// The loops below run for every layer and key head of every token, on up to thousands of blocks. The versions for four values at once add up in the
// same order as the plain ones, bit for bit.

/// Sum of the values below the limit, and the number of those at or above it.
#[cfg(any(test, not(target_arch = "x86_64")))]
fn tally_plain(u: &[f32], limit: f32) -> (f32, usize) {
    let (mut s, mut below) = ([0.0f32; 16], 0);
    let whole = u.len() / 16 * 16;
    for x in u[..whole].chunks_exact(16) {
        for i in 0..16 {
            if x[i] < limit {
                s[i] += x[i];
                below += 1;
            }
        }
    }
    let t: [f32; 4] = std::array::from_fn(|i| (s[i] + s[4 + i]) + (s[8 + i] + s[12 + i]));
    tally_rest(&u[whole..], limit, t[0] + t[1] + t[2] + t[3], whole - below)
}

fn tally_rest(u: &[f32], limit: f32, mut sum: f32, mut sure: usize) -> (f32, usize) {
    for &x in u {
        if x < limit { sum += x } else { sure += 1 }
    }
    (sum, sure)
}

/// Systematic sampling: a random start `run` below 1, then a block each time the running sum of the probabilities u*f passes the next integer.
/// Blocks at or above the limit are certain and do not count. u[0] belongs to block 1.
fn walk_from(mut b: usize, u: &[f32], f: f32, limit: f32, mut run: f32, out: &mut Vec<Pick>) {
    while b < u.len() {
        let x = u[b];
        b += 1;
        if x >= limit {
            out.push(Pick { block: b as u32, weight: 1.0 });
            continue;
        }
        run += x * f;
        if run >= 1.0 {
            out.push(Pick { block: b as u32, weight: 1.0 / (x * f) });
            run -= 1.0;
        }
    }
}

#[cfg(any(test, not(target_arch = "x86_64")))]
fn walk_plain(u: &[f32], f: f32, limit: f32, mut run: f32, out: &mut Vec<Pick>) {
    let whole = u.len() / 4 * 4;
    for b in (0..whole).step_by(4) {
        let below: [bool; 4] = std::array::from_fn(|i| u[b + i] < limit);
        let p: [f32; 4] = std::array::from_fn(|i| if below[i] { u[b + i] * f } else { 0.0 });
        // running sums in the order of the version for four at once
        let a = [p[0], p[1] + p[0], (p[2] + p[1]) + p[0], (p[3] + p[2]) + (p[1] + p[0])].map(|x| run + x);
        let whole = a.map(|x| x as i32);
        for i in 0..4 {
            if !below[i] || whole[i] != if i == 0 { 0 } else { whole[i - 1] } {
                out.push(Pick { block: (b + i + 1) as u32, weight: if p[i] > 0.0 { 1.0 / p[i] } else { 1.0 } });
            }
        }
        run = a[3] - whole[3] as f32;
    }
    walk_from(whole, u, f, limit, run, out);
}

#[cfg(target_arch = "x86_64")]
mod four {
    use super::{Pick, tally_rest, walk_from};
    use std::arch::x86_64::*;

    // every x86-64 processor has SSE2
    pub fn tally(u: &[f32], limit: f32) -> (f32, usize) {
        let whole = u.len() / 16 * 16;
        let (mut t, mut k) = ([0.0f32; 4], [0i32; 4]);
        unsafe {
            let l = _mm_set1_ps(limit);
            let (mut s, mut c) = ([_mm_setzero_ps(); 4], _mm_setzero_si128());
            for b in (0..whole).step_by(4) {
                let x = _mm_loadu_ps(u.as_ptr().add(b));
                let below = _mm_cmplt_ps(x, l);
                let i = b / 4 % 4;
                s[i] = _mm_add_ps(s[i], _mm_and_ps(x, below));
                c = _mm_sub_epi32(c, _mm_castps_si128(below));
            }
            _mm_storeu_ps(t.as_mut_ptr(), _mm_add_ps(_mm_add_ps(s[0], s[1]), _mm_add_ps(s[2], s[3])));
            _mm_storeu_si128(k.as_mut_ptr().cast(), c);
        }
        tally_rest(&u[whole..], limit, t[0] + t[1] + t[2] + t[3], whole - (k[0] + k[1] + k[2] + k[3]) as usize)
    }

    pub fn walk(u: &[f32], f: f32, limit: f32, run: f32, out: &mut Vec<Pick>) {
        let whole = u.len() / 4 * 4;
        out.reserve(whole + 1);
        let rest = unsafe {
            let (vf, l, mut r) = (_mm_set1_ps(f), _mm_set1_ps(limit), _mm_set1_ps(run));
            for b in (0..whole).step_by(4) {
                let x = _mm_loadu_ps(u.as_ptr().add(b));
                let below = _mm_cmplt_ps(x, l);
                let p = _mm_mul_ps(_mm_and_ps(x, below), vf);
                let a = _mm_add_ps(p, _mm_castsi128_ps(_mm_slli_si128::<4>(_mm_castps_si128(p))));
                let a = _mm_add_ps(r, _mm_add_ps(a, _mm_castsi128_ps(_mm_slli_si128::<8>(_mm_castps_si128(a)))));
                let whole = _mm_cvttps_epi32(a);
                let same = _mm_cmpeq_epi32(whole, _mm_slli_si128::<4>(whole)); // r is below 1
                let take = 0xf & !_mm_movemask_ps(_mm_and_ps(_mm_castsi128_ps(same), below));
                let next = _mm_sub_ps(a, _mm_cvtepi32_ps(whole));
                r = _mm_shuffle_ps::<0xff>(next, next);
                if take == 0 {
                    continue;
                }
                let mut q = [0.0f32; 4];
                _mm_storeu_ps(q.as_mut_ptr(), p);
                // room for all four was reserved: write each, keep those that count
                let mut n = out.len();
                for (i, &q) in q.iter().enumerate() {
                    out.as_mut_ptr().add(n).write(Pick { block: (b + i + 1) as u32, weight: if q > 0.0 { 1.0 / q } else { 1.0 } });
                    n += (take >> i & 1) as usize;
                }
                out.set_len(n);
            }
            _mm_cvtss_f32(r)
        };
        walk_from(whole, u, f, limit, rest, out);
    }

    /// The chance of each old block: the attention it or the one before it held, plus a floor, or certain. x[0] is left alone.
    pub fn chances(held: &[f32], floor: f32, sure: f32, certain: f32, x: &mut [f32]) -> usize {
        let mut b = 1;
        unsafe {
            let (vf, vs, vc) = (_mm_set1_ps(floor), _mm_set1_ps(sure), _mm_set1_ps(certain));
            while b + 4 <= x.len() {
                let h = _mm_max_ps(_mm_loadu_ps(held.as_ptr().add(b)), _mm_loadu_ps(held.as_ptr().add(b - 1)));
                let is = _mm_cmpge_ps(h, vs);
                _mm_storeu_ps(x.as_mut_ptr().add(b), _mm_or_ps(_mm_and_ps(is, vc), _mm_andnot_ps(is, _mm_add_ps(h, vf))));
                b += 4;
            }
        }
        b
    }
}

#[cfg(target_arch = "x86_64")]
use four::{chances, tally, walk};
#[cfg(not(target_arch = "x86_64"))]
use {tally_plain as tally, walk_plain as walk};
#[cfg(not(target_arch = "x86_64"))]
fn chances(_: &[f32], _: f32, _: f32, _: f32, _: &mut [f32]) -> usize {
    1
}

// tl: implements ferrous-fork/REQ-0008, ferrous-fork/REQ-0013
fn draw_blocks(u: &[f32], want: f64, mut limit: f32, seed: u32, out: &mut Vec<Pick>) {
    out.clear();
    if u.is_empty() {
        return;
    }
    // block 0 is always taken, the walk numbers the blocks from 1 on
    out.push(Pick { block: 0, weight: 1.0 });
    let u = &u[1..];
    let want = want.min(u.len() as f64);
    // probability u*f. Those above 1 are certain, which leaves the rest a larger f, which may make more of them certain
    let f = loop {
        let (sum, sure) = tally(u, limit);
        let f = if sum > 0.0 && want > sure as f64 { ((want - sure as f64) / sum as f64) as f32 } else { 0.0 };
        let next = if f > 0.0 { 1.0 / f } else { f32::INFINITY };
        if next >= limit {
            break f;
        }
        limit = next;
    };
    let mut s = seed.wrapping_mul(2654435761) | 1;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    walk(u, f, limit, (s >> 8) as f32 * (1.0 / 16777216.0), out);
}

/// Draws about `want` of the blocks 1.. with probabilities in proportion to `u`; block 0 is always taken.
pub fn draw(u: &[f32], want: f64, seed: u32, out: &mut Vec<Pick>) {
    draw_blocks(u, want, f32::INFINITY, seed, out);
}

/// Which blocks to read of `n_cells` tokens. `held`: the largest share of a head's attention that each of the old blocks held lately; empty to
/// read everything. `tmp` is only room to work in.
// tl: implements ferrous-fork/REQ-0006, ferrous-fork/REQ-0007
pub fn choose(share: f32, held: &[f32], n_cells: usize, seed: u32, tmp: &mut Vec<f32>, out: &mut Vec<Pick>) {
    let n_old = held.len();
    out.clear();
    if n_old > 0 {
        // block 0 and the newest are read anyway
        let want = share as f64 * n_cells as f64 / W as f64 - (n_cells - n_old * W) as f64 / W as f64 - 1.0;
        let floor = FLOOR / n_old as f32;
        tmp.clear();
        tmp.resize(n_old, 0.0);
        for b in chances(held, floor, SURE, CERTAIN, tmp)..n_old {
            let h = if held[b] > held[b - 1] { held[b] } else { held[b - 1] };
            tmp[b] = if h >= SURE { CERTAIN } else { h + floor };
        }
        let (_, sure) = tally(tmp, CERTAIN);
        // what mattered lately is read even if that is more than the share
        draw_blocks(tmp, want.max(sure as f64 + 1.0), CERTAIN, seed, out);
    }
    out.extend((n_old..n_cells.div_ceil(W)).map(|b| Pick { block: b as u32, weight: 1.0 }));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shift(s: &mut u32) -> u32 {
        *s ^= *s << 13;
        *s ^= *s >> 17;
        *s ^= *s << 5;
        *s
    }

    fn unit(s: &mut u32) -> f32 {
        (shift(s) >> 8) as f32 * (1.0 / 16777216.0)
    }

    /// made-up shares of the attention, as in testdata/choices.cpp
    fn held(kind: u32, n: usize, mut s: u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                let u = unit(&mut s);
                let sq = u * u;
                match kind {
                    0 => 0.0,
                    1 => sq * sq * 0.02,
                    2 => if u < 0.02 { u * 10.0 } else { sq * 0.001 },
                    _ => if u < 0.3 { 0.0 } else { u * 0.06 },
                }
            })
            .collect()
    }

    pub fn fnv(h: u64, bytes: &[u8]) -> u64 {
        bytes.iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
    }

    // tl: verifies ferrous-fork/REQ-0013
    #[test]
    fn blocks_are_chosen_as_in_the_llama_cpp_fork() {
        let (mut tmp, mut p, mut n) = (Vec::new(), Vec::new(), 0);
        for line in include_str!("../../testdata/choices.txt").lines().filter(|l| l.starts_with("blocks")) {
            let w: Vec<&str> = line.split_whitespace().collect();
            let (cells, share, seed, kind) = (w[1].parse().unwrap(), w[2].parse().unwrap(), w[3].parse::<u32>().unwrap(), w[4].parse().unwrap());
            choose(share, &held(kind, n_old(cells), seed ^ 0x5bd1e995), cells, seed, &mut tmp, &mut p);
            let h = p.iter().fold(0xcbf29ce484222325, |h, x| fnv(fnv(h, &x.block.to_le_bytes()), &x.weight.to_bits().to_le_bytes()));
            assert_eq!((p.len().to_string(), format!("{h:016x}")), (w[6].to_string(), w[7].to_string()), "{line}");
            n += 1;
        }
        assert_eq!(n, 288);
    }

    // tl: verifies ferrous-fork/REQ-0008
    #[test]
    fn a_drawn_block_counts_one_over_its_probability() {
        let mut s = 7;
        let u: Vec<f32> = (0..100).map(|_| unit(&mut s).powi(4) + 0.02).collect();
        let x: Vec<f64> = (0..100).map(|_| unit(&mut s) as f64).collect();
        let (mut p, mut mean, mut n) = (Vec::new(), 0.0, 0);
        for seed in 0..20000 {
            draw(&u, 20.0, seed, &mut p);
            assert!(p[0] == Pick { block: 0, weight: 1.0 } && (20..=22).contains(&p.len()) && p.windows(2).all(|w| w[0].block < w[1].block));
            mean += p.iter().map(|p| p.weight as f64 * x[p.block as usize]).sum::<f64>() / 20000.0;
            n += p.len() - 1;
        }
        let all: f64 = x.iter().sum();
        assert!((mean / all - 1.0).abs() < 0.01, "{mean} instead of {all}");
        assert!((n as f64 / 20000.0 - 20.0).abs() < 0.1);
    }

    // tl: verifies ferrous-fork/REQ-0006, ferrous-fork/REQ-0007
    #[test]
    fn what_is_certain_is_always_read() {
        let (mut tmp, mut p, mut s) = (Vec::new(), Vec::new(), 99);
        for n_cells in [330, 2000, 30000] {
            let n = n_old(n_cells);
            let mut h = held(1, n, 5);
            for b in [3, n / 2, n - 1] {
                h[b] = 0.05;
            }
            let mut read = 0;
            for _ in 0..200 {
                choose(0.25, &h, n_cells, shift(&mut s), &mut tmp, &mut p);
                let has = |b: usize| p.iter().any(|p| *p == Pick { block: b as u32, weight: 1.0 });
                assert!(has(0) && has(3) && has(4) && has(n / 2) && has(n / 2 + 1) && has(n - 1));
                assert!((n..n_cells.div_ceil(W)).all(has));
                assert!(p.iter().all(|p| p.weight >= 1.0 && (p.block as usize) < n_cells.div_ceil(W)));
                read += p.len();
            }
            let share = (read / 200 * W) as f64 / n_cells as f64;
            assert!(n_cells < 2000 || (share - 0.25).abs() < 0.03, "{share} of {n_cells} tokens");
        }
        // nothing remembered, or everything asked for: everything is read
        choose(0.25, &[], 1000, 1, &mut tmp, &mut p);
        assert!(p.iter().enumerate().all(|(i, p)| *p == Pick { block: i as u32, weight: 1.0 }) && p.len() == 32);
    }

    // tl: verifies ferrous-fork/REQ-0010
    #[test]
    fn four_at_once_add_up_like_one_at_a_time() {
        let mut s = 3;
        for n in 0..70 {
            let u: Vec<f32> = (0..n).map(|_| unit(&mut s).powi(3)).collect();
            for limit in [0.0, 0.2, 0.9, f32::INFINITY] {
                assert_eq!(tally(&u, limit), tally_plain(&u, limit));
                for f in [0.1, 0.7, 1.0] {
                    let (mut a, mut b) = (Vec::new(), Vec::new());
                    let run = unit(&mut s);
                    walk(&u, f, limit, run, &mut a);
                    walk_plain(&u, f, limit, run, &mut b);
                    assert_eq!(a, b);
                }
            }
        }
    }
}
