//! Where the words of a chat were said: for every token the blocks that hold it. A name that comes up again in a long prompt leads back to what was said
//! about it. The same rule as `src/llama-attn-words.cpp` of the fork rhodium-org/llama.cpp, written anew.

use std::collections::HashMap;

use super::blocks::W;

/// stands for a token that nobody told of
const UNKNOWN: u32 = u32::MAX;

#[derive(Default)]
pub struct Words {
    /// what is in the memory, by position
    tokens: Vec<u32>,
    /// the blocks that hold a token, in order; of the first `indexed` tokens, because only reading with far tokens asks for it
    at: HashMap<u32, Vec<u32>>,
    indexed: usize,
}

impl Words {
    /// `tokens` are written into the memory from `pos` on. What was there and behind it is gone, so this is all that a chat which goes back needs.
    pub fn follow(&mut self, pos: usize, tokens: &[u32]) {
        let whole = pos / W * W;
        if whole < self.indexed {
            for t in &self.tokens[whole..self.indexed] {
                let blocks = self.at.get_mut(t).expect("an indexed token has a list");
                while blocks.last().is_some_and(|&b| b as usize >= whole / W) {
                    blocks.pop();
                }
            }
            self.indexed = whole;
        }
        // shorter as a rule; should the memory have grown in another way, the positions stay right all the same
        self.tokens.resize(pos, UNKNOWN);
        self.tokens.extend_from_slice(tokens);
    }

    /// At most `n` of the blocks `from..to`, those that hold the rarest of the newest `n_new` words, in order.
    // tl: implements ferrous-fork/REQ-0013, ferrous-fork/REQ-0033
    pub fn find(&mut self, n_new: usize, from: usize, to: usize, n: usize, out: &mut Vec<u32>) {
        out.clear();
        if n == 0 || to <= from {
            return;
        }
        for (i, &t) in self.tokens.iter().enumerate().skip(self.indexed) {
            let (b, blocks) = ((i / W) as u32, self.at.entry(t).or_default());
            if blocks.last() != Some(&b) {
                blocks.push(b);
            }
        }
        self.indexed = self.tokens.len();

        let mut words = self.tokens[self.tokens.len().saturating_sub(n_new)..].to_vec();
        words.sort_unstable();
        words.dedup();
        let mut score = vec![0.0f64; to - from];
        for w in &words {
            let blocks = &self.at[w];
            let before = |end: usize| blocks.partition_point(|&b| (b as usize) < end);
            let inside = &blocks[before(from)..before(to)];
            if !inside.is_empty() {
                // the fourth power lets one name that was mentioned once win over many half common words
                let rare = ((to - from) as f64 / inside.len() as f64).ln();
                inside.iter().for_each(|&b| score[b as usize - from] += rare * rare * rare * rare);
            }
        }
        out.extend((from..to).filter(|b| score[b - from] > 0.0).map(|b| b as u32));
        if out.len() > n {
            let of = |b: u32| score[b as usize - from];
            out.select_nth_unstable_by(n, |&a, &b| of(b).total_cmp(&of(a)).then(b.cmp(&a)));
            out.truncate(n);
            out.sort_unstable();
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::super::read::{self, Entry};
    use super::*;

    /// made-up texts, as in testdata/choices.cpp: many common words and some rare ones, more of them in the second kind
    fn text(kind: u32, n: usize, mut s: u32) -> Vec<u32> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                let u = (s >> 8) as f32 * (1.0 / 16777216.0);
                let x = if kind == 0 { u * u * u * u } else { u * u };
                (x * 20000.0) as u32
            })
            .collect()
    }

    pub fn fnv(h: u64, x: &[u8]) -> u64 {
        x.iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
    }

    // tl: verifies ferrous-fork/REQ-0013, ferrous-fork/REQ-0033
    #[test]
    fn words_lead_to_the_same_blocks_as_in_the_llama_cpp_fork() {
        let (mut sure, mut list, mut lines) = (Vec::new(), Vec::new(), 0);
        for line in include_str!("../../testdata/choices.txt").lines().filter(|l| l.starts_with("words")) {
            let w: Vec<&str> = line.split_whitespace().collect();
            let [n, t, far, kind, seed] = [w[1], w[2], w[3], w[4], w[5]].map(|x| x.parse::<usize>().unwrap());
            let want: Vec<&str> = w[7..].to_vec();
            assert_eq!(read::applies(far, n, t, 1000), want[0] != "0", "{line}");
            lines += 1;
            if want[0] == "0" {
                continue;
            }
            let mut words = Words::default();
            words.follow(0, &text(kind as u32, n, seed as u32 ^ 0x5bd1e995));
            read::by_words(&mut words, far, n, t, &mut sure);
            let h = sure.iter().fold(0xcbf29ce484222325, |h, b| fnv(h, &b.to_le_bytes()));
            assert_eq!((sure.len().to_string(), format!("{h:016x}")), (want[2].into(), want[3].into()), "{line}");
            read::choose(far, read::LIMIT, n, t, seed as u32, &sure, &mut list);
            let (mut h, mut cells, mut lw) = (0xcbf29ce484222325, 0, 0.0);
            for e in &list {
                for c in (e.block as usize * W..(e.block as usize + 1) * W).filter(|&c| c < n) {
                    h = fnv(h, &(c as i32).to_le_bytes());
                    cells += 1;
                    lw += e.log_weight as f64;
                }
            }
            assert_eq!((cells.to_string(), format!("{h:016x}")), (want[0].into(), want[1].into()), "{line}");
            let sum: f64 = want[4].parse().unwrap();
            assert!((lw - sum).abs() <= 1e-5 * sum.max(1.0), "{line}: {lw}");
        }
        assert_eq!(lines, 72);
    }

    // tl: verifies ferrous-fork/REQ-0033
    #[test]
    fn a_rare_word_leads_back_to_its_block() {
        let n = 40000;
        let mut tokens: Vec<u32> = text(0, n, 7).iter().map(|t| t % 300).collect();
        for (i, name) in [(3000, 20001), (21000, 20002), (n - 9, 20001), (n - 3, 20002)] {
            tokens[i] = name;
        }
        let (mut words, mut sure, mut list, mut free) = (Words::default(), Vec::new(), Vec::new(), Vec::new());
        words.follow(0, &tokens);
        for far in [64, 1024, 4096] {
            read::by_words(&mut words, far, n, 16, &mut sure);
            assert!(sure.len() == far / W / 2 && (far == 64 || (sure.contains(&(3000 / 32)) && sure.contains(&(21000 / 32)))), "{far}: {sure:?}");
            for seed in 0..50 {
                read::choose(far, read::LIMIT, n, 16, seed, &sure, &mut list);
                read::choose(far, read::LIMIT, n, 16, seed, &[], &mut free);
                // each once and in order, the words' blocks count once, and the list is no longer than without them
                assert!(list.windows(2).all(|w| w[0].block < w[1].block) && list.len().abs_diff(free.len()) <= 1);
                assert!(sure.iter().all(|&b| list.contains(&Entry { block: b, log_weight: 0.0 })));
            }
        }
    }

    // tl: verifies ferrous-fork/REQ-0033
    #[test]
    fn the_words_are_those_of_the_memory() {
        let (a, b) = (text(0, 9000, 1), text(1, 9000, 2));
        let (mut words, mut got, mut want) = (Words::default(), Vec::new(), Vec::new());
        // what is in the memory: where it goes back to, what is written there
        let mut memory: Vec<u32> = Vec::new();
        let mut write = |words: &mut Words, pos: usize, tokens: &[u32]| {
            words.follow(pos, tokens);
            memory.truncate(pos);
            memory.extend(tokens);
            for n_new in [5, 16, 500] {
                let to = memory.len() / W;
                words.find(n_new, 8.min(to), to, 20, &mut got);
                let mut fresh = Words::default();
                fresh.follow(0, &memory);
                fresh.find(n_new, 8.min(to), to, 20, &mut want);
                assert!(got == want && (to <= 8 || !got.is_empty()), "{} tokens, back to {pos}", memory.len());
            }
        };
        write(&mut words, 0, &a[..8000]);
        // the end is replaced, in the middle of a block and at its start
        write(&mut words, 7001, &b[..700]);
        write(&mut words, 7008, &b[700..716]);
        write(&mut words, 7024, &b[..1]);
        // guesses, of which two stay
        write(&mut words, 7025, &[17, 18, 19, 20, 21]);
        write(&mut words, 7027, &[18]);
        // the same batch again, and again
        for _ in 0..3 {
            write(&mut words, 7012, &a[3000..3016]);
        }
        // cleared, and another chat
        write(&mut words, 0, &b[..16]);
        write(&mut words, 16, &b[16..6000]);
        // tokens that nobody told of: those before and after them keep their places
        words.follow(6400, &a[..16]);
        words.find(16, 0, 200, 200, &mut got);
        let holds = |t: &[u32]| t.iter().any(|t| a[..16].contains(t));
        let places: Vec<u32> = (0..200).filter(|&x| (x as usize * W) < 6000 && holds(&b[x as usize * W..(x as usize * W + W).min(6000)])).collect();
        assert_eq!(got, places);
    }
}
