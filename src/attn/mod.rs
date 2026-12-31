//! What the fork rhodium-org/ferrous-llm adds to the attention: shared reads, guided blocks for replies, and a random butterfly for reading long
//! prompts. The graph in `idd/` says why each part exists. None of this is in the original project.

pub mod blocks;
pub mod read;
