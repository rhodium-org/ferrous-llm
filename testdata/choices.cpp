// Records what the code of the fork rhodium-org/llama.cpp chooses, for the test that this fork chooses the same. Not part of the engine.
// Written against its commit 04d3a03. From the top of that source tree, with a build of it in build/:
//   g++ -std=c++17 -O2 -ffp-contract=off -Isrc -Iinclude -Iggml/include PATH/choices.cpp src/llama-attn-blocks.cpp src/llama-attn-read.cpp \
//       src/llama-attn-words.cpp -Lbuild/bin -lllama -lggml-base -lggml -Wl,-rpath,build/bin -o choices && ./choices > PATH/choices.txt
// Lines: "blocks" cells share seed kind | blocks chosen, FNV-1a of (block, bits of the weight)
//        "read" cells tokens far seed | cells chosen at random without a limit, FNV-1a of the cells, sum of the logarithms of the weights
//        "words" cells tokens far kind seed | the same with half by words and the limit, but after the FNV-1a: blocks that the words chose, FNV-1a of these
#include "llama-attn-blocks.h"
#include "llama-attn-read.h"
#include "llama-attn-words.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

struct fnv {
    uint64_t h = 0xcbf29ce484222325ull;
    void add(const void * p, size_t n) { for (size_t i = 0; i < n; ++i) { h = (h ^ ((const uint8_t *) p)[i])*0x100000001b3ull; } }
};

// made-up shares of the attention, the same as in the test
static std::vector<float> held(int kind, int64_t n, uint32_t s) {
    std::vector<float> r(n);
    for (auto & x : r) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        const float u = (s >> 8)*(1.0f/16777216.0f), sq = u*u;
        x = kind == 0 ? 0.0f : kind == 1 ? sq*sq*0.02f : kind == 2 ? (u < 0.02f ? u*10.0f : sq*0.001f) : (u < 0.3f ? 0.0f : u*0.06f);
    }
    return r;
}

// made-up texts, the same as in the test
static llama_attn_words::chat text(int kind, int64_t n, uint32_t s) {
    llama_attn_words::chat c;
    for (int64_t i = 0; i < n; ++i) {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        const float u = (s >> 8)*(1.0f/16777216.0f), x = kind == 0 ? u*u*u*u : u*u;
        c.add((llama_token) (x*20000.0f));
    }
    return c;
}

int main() {
    std::vector<llama_attn_blocks::pick> p;
    for (int64_t n : { 300, 1000, 1023, 6833, 29983, 119932 }) for (float share : { 0.5f, 0.25f, 0.125f, 0.05f }) for (uint32_t seed : { 1u, 12345u, 0xDEADBEEFu }) for (int kind = 0; kind < 4; ++kind) {
        llama_attn_blocks a;
        a.share = share;
        const int64_t n_old = llama_attn_blocks::n_old(n);
        const auto h = held(kind, n_old, seed ^ 0x5bd1e995u);
        a.choose(h.data(), n_old, n, seed, p);
        fnv f;
        for (auto & x : p) { f.add(&x.block, 4); f.add(&x.weight, 4); }
        printf("blocks %d %g %u %d | %zu %016llx\n", (int) n, share, seed, kind, p.size(), (unsigned long long) f.h);
    }
    for (int64_t n : { 5200, 10000, 29984, 119936 }) for (int64_t t : { 16, 256, 512 }) for (int far : { 0, 1024, 4096 }) for (uint32_t seed : { 1u, 0xDEADBEEFu }) {
        llama_attn_read r;
        r.far = far;
        r.limit = 0.0f;
        if (r.n_list(n, t, 0) == 0) { printf("read %d %d %d %u | 0 0 0\n", (int) n, (int) t, far, seed); continue; }
        std::vector<int32_t> c;
        std::vector<float> lw;
        r.choose(n, t, seed, c, lw);
        fnv f;
        double sum = 0.0;
        for (size_t i = 0; i < c.size(); ++i) { f.add(&c[i], 4); sum += lw[i]; }
        printf("read %d %d %d %u | %zu %016llx %.6f\n", (int) n, (int) t, far, seed, c.size(), (unsigned long long) f.h, sum);
    }
    for (int64_t n : { 10000, 29984, 119936 }) for (int64_t t : { 16, 256, 512 }) for (int far : { 1024, 4096 }) for (int kind : { 0, 1 }) for (uint32_t seed : { 1u, 0xDEADBEEFu }) {
        llama_attn_read r;
        r.far = far;
        printf("words %d %d %d %d %u | ", (int) n, (int) t, far, kind, seed);
        if (r.n_list(n, t, 0) == 0) { printf("0 0 0 0 0\n"); continue; }
        constexpr int64_t W = llama_attn_read::W, FIRST = llama_attn_read::FIRST, NEWEST = llama_attn_read::NEWEST;
        std::vector<int32_t> c, certain;
        std::vector<float> lw;
        // as llm_graph_input_attn_read::set_input does
        text(kind, n, seed ^ 0x5bd1e995u).find(t, FIRST/W, (n - t - NEWEST)/W, (int64_t) (r.words*far/W), certain);
        fnv f, g;
        for (auto & b : certain) { g.add(&b, 4); b -= FIRST/W; }
        r.choose(n, t, seed, c, lw, certain);
        double sum = 0.0;
        for (size_t i = 0; i < c.size(); ++i) { f.add(&c[i], 4); sum += lw[i]; }
        printf("%zu %016llx %zu %016llx %.6f\n", c.size(), (unsigned long long) f.h, certain.size(), (unsigned long long) g.h, sum);
    }
    // the library has the same static objects as the files compiled in here, and they cannot be destroyed twice
    fflush(stdout);
    _Exit(0);
}
