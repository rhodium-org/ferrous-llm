//! Which part of the past the tokens of a long prompt see: the first tokens, the newest ones, and blocks from in between. Half of these hold the rarest
//! words of what is read. The others are random, the same number for every doubling of the distance, counted one over their probability up to a limit. The
//! same rules, constants and random draws as `src/llama-attn-read.cpp` of the fork rhodium-org/llama.cpp. That is a fixed amount for each token, however
//! long the text.

use super::blocks::{Pick, W, draw};
use super::words::Words;

const FIRST: usize = 256;
const NEWEST: usize = 1024;
/// So many tokens at the end of a prompt see everything, because the question is usually there. In the llama.cpp fork that is the last batch, which has
/// up to 512 tokens; the batches of this engine have 16.
const LAST: usize = 256;
/// The most that a drawn block counts. Without a limit one from the oldest part of a very long text would count hundreds of times and drown the others.
pub const LIMIT: f32 = 16.0;

/// A block of `W` tokens to read, and what to add to its scores.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entry {
    pub block: u32,
    pub log_weight: f32,
}

/// Is a batch of `n_tokens` tokens, the last of `n_cells`, read with a part of the past, when `follows` tokens of the prompt come after it? There is
/// nothing to gain below twice the length of a list.
// tl: implements ferrous-fork/REQ-0012
pub fn applies(far: usize, n_cells: usize, n_tokens: usize, follows: usize) -> bool {
    let list = (FIRST + far + NEWEST + W + n_tokens).next_multiple_of(256);
    follows >= LAST && n_tokens > 1 && n_cells >= 2 * list
}

/// The blocks in between that the rarest words of such a batch lead to, half of the far tokens and the same in every layer.
// tl: implements ferrous-fork/REQ-0033
pub fn by_words(words: &mut Words, far: usize, n_cells: usize, n_tokens: usize, out: &mut Vec<u32>) {
    words.find(n_tokens, FIRST / W, (n_cells - n_tokens - NEWEST) / W, far / (2 * W), out);
}

/// The blocks that such a batch reads, in order. The tokens of the batch are the last of them. Blocks of `sure` lie in between and count once; the rest of
/// the far tokens is drawn from the others, and a drawn block counts one over its probability, but at most `limit` times.
// tl: implements ferrous-fork/REQ-0012, ferrous-fork/REQ-0013, ferrous-fork/REQ-0027, ferrous-fork/REQ-0033
pub fn choose(far: usize, limit: f32, n_cells: usize, n_tokens: usize, seed: u32, sure: &[u32], out: &mut Vec<Entry>) {
    out.clear();
    let once = |b: usize| Entry { block: b as u32, log_weight: 0.0 };
    let n_far = (n_cells - n_tokens - NEWEST - FIRST) / W; // blocks in between
    out.extend((0..FIRST / W).map(once));
    if far > 0 {
        // distance of a block to the newest tokens in units of NEWEST: below 1, 1 to 2, 2 to 4, ... each of these gets the same chance
        let doubling = |b: usize| usize::BITS - ((n_far - 1 - b) * W / NEWEST).leading_zeros();
        let mut count = [0u32; 64];
        for b in 0..n_far {
            count[doubling(b) as usize] += 1;
        }
        // draw always takes the first block, so there is one more that means nothing
        let before = FIRST / W - 1;
        let mut u: Vec<f32> = std::iter::once(0.0).chain((0..n_far).map(|b| 1.0 / count[doubling(b) as usize] as f32)).collect();
        sure.iter().for_each(|&b| u[b as usize - before] = 0.0);
        let want = far / W - sure.len();
        let mut picks: Vec<Pick> = Vec::new();
        if want > 0 {
            draw(&u, want as f64, seed, &mut picks);
        }
        let mut sure = sure.iter().map(|&b| once(b as usize)).peekable();
        for p in picks.iter().skip(1).take(want) {
            let drawn = Entry { block: before as u32 + p.block, log_weight: p.weight.min(limit).ln() };
            out.extend(std::iter::from_fn(|| sure.next_if(|s| s.block < drawn.block)));
            out.push(drawn);
        }
        out.extend(sure);
    }
    out.extend((FIRST / W + n_far..n_cells.div_ceil(W)).map(once));
}

#[cfg(test)]
mod tests {
    use super::super::words::tests::fnv;
    use super::*;

    // tl: verifies ferrous-fork/REQ-0013
    #[test]
    fn far_blocks_are_chosen_as_in_the_llama_cpp_fork() {
        let mut list = Vec::new();
        for line in include_str!("../../testdata/choices.txt").lines().filter(|l| l.starts_with("read")) {
            let w: Vec<&str> = line.split_whitespace().collect();
            let [n, t, far] = [w[1], w[2], w[3]].map(|x| x.parse::<usize>().unwrap());
            let (count, hash, sum) = (w[6].parse::<usize>().unwrap(), w[7], w.get(8).map_or(0.0, |x| x.parse::<f64>().unwrap()));
            assert_eq!(applies(far, n, t, 1000), count > 0, "{line}");
            assert!(!applies(far, n, t, 0) && !applies(far, n, t, LAST - 1) && !applies(far, n, 1, 1000));
            if count == 0 {
                continue;
            }
            choose(far, f32::INFINITY, n, t, w[4].parse().unwrap(), &[], &mut list);
            let (mut h, mut cells, mut lw) = (0xcbf29ce484222325u64, 0, 0.0);
            for e in &list {
                for c in (e.block as usize * W..(e.block as usize + 1) * W).filter(|&c| c < n) {
                    h = fnv(h, &(c as i32).to_le_bytes());
                    cells += 1;
                    lw += e.log_weight as f64;
                }
            }
            assert_eq!((cells, format!("{h:016x}").as_str()), (count, hash), "{line}");
            assert!((lw - sum).abs() <= 1e-5 * sum.max(1.0), "{line}: {lw}");
        }
    }

    // tl: verifies ferrous-fork/REQ-0027
    #[test]
    fn a_limit_changes_only_the_weights() {
        let (mut free, mut limited, mut cut) = (Vec::new(), Vec::new(), 0);
        for seed in 0..100 {
            choose(1024, f32::INFINITY, 30000, 16, seed, &[], &mut free);
            choose(1024, LIMIT, 30000, 16, seed, &[], &mut limited);
            assert_eq!(free.len(), limited.len());
            for (f, l) in free.iter().zip(&limited) {
                assert_eq!((f.block, f.log_weight.min(LIMIT.ln())), (l.block, l.log_weight));
                cut += (l.log_weight < f.log_weight) as usize;
            }
        }
        assert!(cut > 100, "some blocks of a long text are rarer than one in 16, here {cut}");
    }

    // tl: verifies ferrous-fork/REQ-0012
    #[test]
    fn a_long_text_is_read_with_the_same_amount_as_a_short_one() {
        let mut list = Vec::new();
        for n in [6000, 30000, 120000] {
            assert!(applies(1024, n, 16, 1000));
            let (mut near, mut far) = (0, 0);
            for seed in 0..500 {
                choose(1024, f32::INFINITY, n, 16, seed, &[], &mut list);
                assert!(list.len() * W <= FIRST + 1024 + NEWEST + 3 * W);
                assert!(list.windows(2).all(|w| w[0].block < w[1].block) && list.last().unwrap().block as usize == (n - 1) / W);
                let drawn = |from: usize, to: usize| list.iter().filter(|e| (from..to).contains(&(e.block as usize * W))).count();
                near += drawn(n - 2 * NEWEST, n - NEWEST - 2 * W);
                far += drawn(n / 3, n / 3 + NEWEST - 2 * W);
            }
            // not the very start: the last doubling is cut off there, so its few blocks get more of the draws
            assert!(near >= far, "the picks get thinner further back: {near} just before the newest, {far} a third into the text");
        }
        assert!(!applies(1024, 5000, 16, 1000));
    }
}
