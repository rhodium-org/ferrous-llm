// Records what the code of the fork rhodium-org/llama.cpp chooses, for the test that this fork chooses the same. Not part of the engine.
// Written against its commit 551ee81. From the top of that source tree, with a build of it in build/:
//   g++ -std=c++17 -O2 -ffp-contract=off -Isrc -Iinclude -Iggml/include PATH/choices.cpp src/llama-attn-blocks.cpp src/llama-attn-read.cpp \
//       -Lbuild/bin -lllama -lggml-base -lggml -Wl,-rpath,build/bin -o choices && ./choices > PATH/choices.txt
// Lines: "blocks" cells share seed kind | blocks chosen, FNV-1a of (block, bits of the weight)
//        "read" cells tokens far seed | cells chosen, FNV-1a of the cells, sum of the logarithms of the weights
#include "llama-attn-blocks.h"
#include "llama-attn-read.h"

#include <cstdio>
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
        if (r.n_list(n, t, 0) == 0) { printf("read %d %d %d %u | 0 0 0\n", (int) n, (int) t, far, seed); continue; }
        std::vector<int32_t> c;
        std::vector<float> lw;
        r.choose(n, t, seed, c, lw);
        fnv f;
        double sum = 0.0;
        for (size_t i = 0; i < c.size(); ++i) { f.add(&c[i], 4); sum += lw[i]; }
        printf("read %d %d %d %u | %zu %016llx %.6f\n", (int) n, (int) t, far, seed, c.size(), (unsigned long long) f.h, sum);
    }
}
