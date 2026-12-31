// Attention that reads every row of keys and values once for all query heads that share it. Part of the fork rhodium-org/ferrous-llm, not of the
// original project; `gqa_attention_f16` in attention.cu gives the same result with other rounding.
//
// The past is a list of blocks of 32 tokens: all of them, or those that were chosen. The list is cut into strands. One warp works through one strand,
// for one token and the G query heads of one key head, and ends with a partial softmax: the largest score, the sum of the weights, and the weighted
// sum of the values. For one new token every warp of a thread block has a strand of its own, and the block puts them together before it leaves its
// part. For the tokens of a prompt the warps of a block take one token each and work through the same strand; they fetch its rows together.
// `attn_shared_merge` puts the parts of a head together.
#include "common.cuh"

// how many rows are asked for at once: a warp that waits for one row at a time spends its life waiting
#define AHEAD 8
#define ROWS 32
#define LOWEST -1e30f

struct attn_entry {
    uint32_t block;
    float log_weight; // is added to the scores of the block
};

// R half precision numbers that lie side by side
template <int R> struct load_row;
template <> struct load_row<2> {
    static __device__ __forceinline__ void run(const __half* p, float* x) {
        const uint32_t w = *(const uint32_t*)p;
        x[0] = __half2float((__half)w);
        x[1] = __half2float((__half)(w >> 16));
    }
};
template <> struct load_row<4> {
    static __device__ __forceinline__ void run(const __half* p, float* x) {
        const uint2 w = *(const uint2*)p;
        x[0] = __half2float((__half)w.x);
        x[1] = __half2float((__half)(w.x >> 16));
        x[2] = __half2float((__half)w.y);
        x[3] = __half2float((__half)(w.y >> 16));
    }
};

template <int R> struct copy_row;
template <> struct copy_row<2> {
    static __device__ __forceinline__ void run(const __half* p, __half* to) { *(uint32_t*)to = *(const uint32_t*)p; }
};
template <> struct copy_row<4> {
    static __device__ __forceinline__ void run(const __half* p, __half* to) { *(uint2*)to = *(const uint2*)p; }
};

// Sums over the lanes of a warp for N heads at once: at every stage two lanes exchange half of what they hold, and each keeps half of the heads.
// At the end lane h holds the sum of head h, for h < N. For 8 heads that takes 9 exchanges instead of 40. For the first stage the heads are laid out
// so that an odd lane has the two of a pair swapped (`paired`): every lane keeps the first and gives the second away.
__device__ __forceinline__ int paired(int g, int lane, int n) { return (lane & 1) && (g ^ 1) < n ? g ^ 1 : g; }

template <int N, int BIT> struct sum_heads {
    static __device__ __forceinline__ float run(float* d, int lane) {
        const bool upper = (lane & BIT) != 0;
        #pragma unroll
        for (int i = 0; i < N / 2; ++i) {
            const float keep = upper ? d[2 * i + 1] : d[2 * i];
            const float give = upper ? d[2 * i] : d[2 * i + 1];
            d[i] = keep + __shfl_xor_sync(0xffffffffu, give, BIT);
        }
        if (N & 1) {
            d[N / 2] = d[N - 1] + __shfl_xor_sync(0xffffffffu, d[N - 1], BIT);
        }
        return sum_heads<(N + 1) / 2, BIT * 2>::run(d, lane);
    }
};
template <int N> struct sum_heads<N, 1> {
    static __device__ __forceinline__ float run(float* d, int lane) {
        #pragma unroll
        for (int i = 0; i < N / 2; ++i) d[i] = d[2 * i] + __shfl_xor_sync(0xffffffffu, d[2 * i + 1], 1);
        if (N & 1) d[N / 2] = d[N - 1] + __shfl_xor_sync(0xffffffffu, d[N - 1], 1);
        return sum_heads<(N + 1) / 2, 2>::run(d, lane);
    }
};
template <int N> struct sum_heads<N, 32> {
    static __device__ __forceinline__ float run(float* d, int) { return d[0]; }
};

// The largest value or the sum of all lanes, in every lane, for G numbers at once
template <int G, bool LARGEST>
__device__ __forceinline__ void of_all_lanes(float* x) {
    #pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const float y = __shfl_xor_sync(0xffffffffu, x[g], bit);
            x[g] = LARGEST ? fmaxf(x[g], y) : x[g] + y;
        }
    }
}

// The weights of a row lie side by side, 4 or 8 of them
template <int G>
__device__ __forceinline__ void get_row(const float* at, float* x) {
    float y[8];
    const float4 a = *(const float4*)at;
    y[0] = a.x; y[1] = a.y; y[2] = a.z; y[3] = a.w;
    if (G > 4) {
        const float4 b = *(const float4*)(at + 4);
        y[4] = b.x; y[5] = b.y; y[6] = b.z; y[7] = b.w;
    }
    #pragma unroll
    for (int g = 0; g < G; ++g) x[g] = y[g];
}

// TEXT: the tokens of a prompt, otherwise one new token
template <int G, int R, bool TEXT>
__device__ __forceinline__ void attn_shared_part(
    const float* __restrict__ Q,            // [batch, n_kv * G, head_dim]
    const __half* __restrict__ K,           // [max_seq, n_kv, head_dim]
    const __half* __restrict__ V,
    const uint32_t* __restrict__ offs,      // where each list starts in `entries`, or null: read everything
    const attn_entry* __restrict__ entries,
    float2* __restrict__ mass,              // [entry][G] largest score so far, sum of the weights of the block relative to it; may be null
    float2* __restrict__ meta,              // [token][query head][part] largest score, sum of the weights
    float* __restrict__ part,               // same, [head_dim] weighted sum of the values
    int n_kv,
    int start_pos,
    const int* __restrict__ d_pos,
    int batch,
    int list,                               // number of the list of the first key head
    int lists_per_head,                     // 1: every key head has its own, 0: all heads use the same
    float scale
) {
    const int HD = 32 * R;
    __shared__ float __align__(16) s_all[8][ROWS][8]; // [warp][row][query head] scores, then weights
    // for a prompt the keys and values of a block, for a new token what four warps hand over: largest score, sum and weighted sums of every head
    const int MORE = TEXT ? ROWS * HD : 4 * G * (2 + HD);
    __shared__ float __align__(16) s_more[MORE];

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int kh = blockIdx.y;
    const int token = TEXT ? blockIdx.z * warps + warp : 0;
    const int strand = TEXT ? blockIdx.x : blockIdx.x * warps + warp;
    const int strands = TEXT ? gridDim.x : gridDim.x * warps;
    if (!TEXT && batch != 1) return;

    const int base = (d_pos != nullptr) ? d_pos[0] : start_pos;
    const int last = base + token;         // the newest token this one sees, itself
    const int newest = base + batch - 1;   // the newest row there is
    const int li = list + kh * lists_per_head;
    const int from = (offs != nullptr) ? (int)offs[li] : 0;
    const int blocks = (offs != nullptr) ? (int)offs[li + 1] - from : newest / ROWS + 1;
    const int i0 = (int)((long long)blocks * strand / strands), i1 = (int)((long long)blocks * (strand + 1) / strands);

    float q[G][R], o[G][R], m[G], l[G];
    // a warp without a token helps to fetch and does nothing else
    const bool idle = token >= batch;
    const float* q_ptr = Q + ((size_t)(idle ? 0 : token) * n_kv + kh) * G * HD + lane * R;
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            q[g][r] = q_ptr[paired(g, lane, G) * HD + r];
            o[g][r] = 0.0f;
        }
        m[g] = LOWEST;
        l[g] = 0.0f;
    }

    float(*s)[8] = s_all[warp];
    const size_t stride = (size_t)n_kv * HD;
    const __half* k_ptr = K + (size_t)kh * HD + lane * R;
    const __half* v_ptr = V + (size_t)kh * HD + lane * R;

    #pragma unroll 1
    for (int i = i0; i < i1; ++i) {
        int block = i;
        float log_weight = 0.0f;
        if (entries != nullptr) {
            const attn_entry e = entries[from + i];
            block = (int)e.block;
            log_weight = e.log_weight;
        }
        const int first = block * ROWS;
        const __half* k_row = k_ptr + (size_t)first * stride;
        const __half* v_row = v_ptr + (size_t)first * stride;
        const __half* k_near = (const __half*)s_more + lane * R; // [row][head_dim]
        const __half* v_near = k_near + ROWS * HD;
        if (TEXT) {
            __syncthreads(); // all are done with the block before
            #pragma unroll
            for (int t = 0; t < ROWS / 8; ++t) {
                const int row = t * 8 + warp;
                const size_t at = (size_t)min(row, newest - first) * stride;
                copy_row<R>::run(k_row + at, (__half*)k_near + row * HD);
                copy_row<R>::run(v_row + at, (__half*)v_near + row * HD);
            }
            __syncthreads();
        }
        const int rows = min(ROWS, last + 1 - first);
        if (rows <= 0 || idle) continue; // a later token of the batch sees it

        // 1. the scores of all rows, row by row, every lane a few columns
        #pragma unroll 1
        for (int t = 0; t < ROWS; t += AHEAD) {
            float x[AHEAD][R];
            #pragma unroll
            for (int u = 0; u < AHEAD; ++u) {
                if (TEXT) load_row<R>::run((const __half*)s_more + lane * R + (t + u) * HD, x[u]);
                else load_row<R>::run(k_row + (size_t)min(t + u, rows - 1) * stride, x[u]);
            }
            #pragma unroll
            for (int u = 0; u < AHEAD; ++u) {
                float d[G];
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    float a = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) a = fmaf(q[g][r], x[u][r], a);
                    d[g] = a;
                }
                const float sum = sum_heads<G, 1>::run(d, lane);
                if (lane < G) s[t + u][lane] = sum;
            }
        }
        __syncwarp();

        // 2. their weights, now every lane has a row
        float score[G], top[G], sum[G];
        get_row<G>(s[lane], score);
        #pragma unroll
        for (int g = 0; g < G; ++g) top[g] = score[g] = (lane < rows) ? score[g] * scale + log_weight : LOWEST;
        of_all_lanes<G, true>(top);
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            top[g] = fmaxf(top[g], m[g]);
            const float a = expf(m[g] - top[g]); // 1 unless there is a new largest score
            m[g] = top[g];
            l[g] *= a;
            #pragma unroll
            for (int r = 0; r < R; ++r) o[g][r] *= a;
            sum[g] = (lane < rows) ? expf(score[g] - m[g]) : 0.0f;
            s[lane][g] = sum[g];
        }
        of_all_lanes<G, false>(sum);
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            l[g] += sum[g];
            if (!TEXT && mass != nullptr && lane == 0) mass[(size_t)(from + i) * G + g] = make_float2(m[g], sum[g]);
        }
        __syncwarp();

        // 3. the values
        #pragma unroll 1
        for (int t = 0; t < ROWS; t += AHEAD) {
            float x[AHEAD][R];
            #pragma unroll
            for (int u = 0; u < AHEAD; ++u) {
                if (TEXT) load_row<R>::run((const __half*)s_more + ROWS * HD + lane * R + (t + u) * HD, x[u]);
                else load_row<R>::run(v_row + (size_t)min(t + u, rows - 1) * stride, x[u]);
            }
            #pragma unroll
            for (int u = 0; u < AHEAD; ++u) {
                float w[G];
                get_row<G>(s[t + u], w);
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) o[g][r] = fmaf(w[g], x[u][r], o[g][r]);
                }
            }
        }
        __syncwarp();
    }

    if (!TEXT) {
        float(*s_over)[G][2 + 32 * R] = (float(*)[G][2 + 32 * R])s_more;
        // half of the warps hand over to the other half, until one has it all
        #pragma unroll 1
        for (int half = warps >> 1; half > 0; half >>= 1) {
            if (warp >= half && warp < 2 * half) {
                float(*to)[2 + 32 * R] = s_over[warp - half];
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    if (lane == 0) {
                        to[g][0] = m[g];
                        to[g][1] = l[g];
                    }
                    #pragma unroll
                    for (int r = 0; r < R; ++r) to[g][2 + lane * R + r] = o[g][r];
                }
            }
            __syncthreads();
            if (warp < half) {
                const float(*of)[2 + 32 * R] = s_over[warp];
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    const float top = fmaxf(m[g], of[g][0]);
                    const float a = expf(m[g] - top), b = expf(of[g][0] - top); // an empty strand has the sum 0
                    l[g] = l[g] * a + of[g][1] * b;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) o[g][r] = o[g][r] * a + of[g][2 + lane * R + r] * b;
                    m[g] = top;
                }
            }
            __syncthreads();
        }
        if (warp > 0) return;
    }
    if (idle) return;

    const int parts = gridDim.x;
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const size_t at = (((size_t)token * n_kv + kh) * G + g) * parts + blockIdx.x;
        if (lane == 0) meta[at] = make_float2(m[g], l[g]);
        #pragma unroll
        for (int r = 0; r < R; ++r) part[at * HD + lane * R + r] = o[g][r];
    }
}

// attn_shared_token: Grid: (parts, n_kv, 1), attn_shared_text: Grid: (parts, n_kv, batch / 8), Block: (256, 1, 1)
#define ATTN_SHARED_PART(NAME, G, D, TEXT)                                                                                                    \
    extern "C" __global__ void NAME##_g##G##_d##D(                                                                                            \
        const float* Q, const __half* K, const __half* V, const uint32_t* offs, const attn_entry* entries, float2* mass, float2* meta,        \
        float* part, int n_kv, int start_pos, const int* d_pos, int batch, int list, int lists_per_head, float scale) {                       \
        attn_shared_part<G, D / 32, TEXT>(Q, K, V, offs, entries, mass, meta, part, n_kv, start_pos, d_pos, batch, list, lists_per_head, scale); \
    }
#define ATTN_SHARED_PARTS(G, D) ATTN_SHARED_PART(attn_shared_token, G, D, false) ATTN_SHARED_PART(attn_shared_text, G, D, true)
#define ATTN_SHARED_GROUPS(D) \
    ATTN_SHARED_PARTS(1, D) ATTN_SHARED_PARTS(2, D) ATTN_SHARED_PARTS(3, D) ATTN_SHARED_PARTS(4, D) \
    ATTN_SHARED_PARTS(5, D) ATTN_SHARED_PARTS(6, D) ATTN_SHARED_PARTS(7, D) ATTN_SHARED_PARTS(8, D)
ATTN_SHARED_GROUPS(64)
ATTN_SHARED_GROUPS(128)

// Puts the parts of one query head together and writes the result as `gqa_attention_f16` does, as numbers or as Q8_1.
// Grid: (n_q, batch, 1), Block: (128, 1, 1)
extern "C" __global__ void attn_shared_merge(
    const float2* __restrict__ meta,
    const float* __restrict__ part,
    float2* __restrict__ total,         // [query head] of the first token: largest score, one over the sum of the weights
    float* __restrict__ out,            // [batch, n_q, head_dim], may be null
    block_q8_1* __restrict__ out_q8,    // [batch, n_q * head_dim / 32], may be null
    int n_q,
    int head_dim,
    int parts                           // at most 256
) {
    const int qh = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float s_w[256], s_r[4], s_o[4 * 256];
    const size_t at = ((size_t)b * n_q + qh) * parts;

    float top = LOWEST;
    for (int s = tid; s < parts; s += blockDim.x) {
        const float2 v = meta[at + s];
        if (v.y > 0.0f) top = fmaxf(top, v.x);
    }
    top = warp_reduce_max(top);
    if (lane == 0) s_r[warp] = top;
    __syncthreads();
    top = fmaxf(fmaxf(s_r[0], s_r[1]), fmaxf(s_r[2], s_r[3]));
    __syncthreads();

    float sum = 0.0f;
    for (int s = tid; s < parts; s += blockDim.x) {
        const float2 v = meta[at + s];
        const float w = (v.y > 0.0f) ? expf(v.x - top) : 0.0f;
        s_w[s] = w;
        sum += v.y * w;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_r[warp] = sum;
    __syncthreads();
    sum = s_r[0] + s_r[1] + s_r[2] + s_r[3];
    const float inv = (sum > 0.0f) ? 1.0f / sum : 0.0f;
    if (total != nullptr && b == 0 && tid == 0) total[qh] = make_float2(top, inv);

    const int reps = head_dim >> 5; // at most 4
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 8
    for (int s = warp; s < parts; s += 4) {
        const float w = s_w[s];
        const float* p = part + (at + s) * head_dim + lane;
        #pragma unroll
        for (int r = 0; r < 4; ++r) a[r] += (r < reps) ? w * p[r * 32] : 0.0f;
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) s_o[warp * 256 + r * 32 + lane] = a[r];
    __syncthreads();

    const size_t row = ((size_t)b * n_q + qh);
    for (int sb = warp; sb < reps; sb += 4) {
        const int d = sb * 32 + lane;
        const float val = (s_o[d] + s_o[256 + d] + s_o[512 + d] + s_o[768 + d]) * inv;
        if (out != nullptr) out[row * head_dim + d] = val;
        if (out_q8 != nullptr) {
            float amax = warp_reduce_max(fabsf(val));
            amax = __shfl_sync(0xffffffffu, amax, 0);
            const float q_d = amax / 127.0f;
            const float inv_d = (q_d > 0.0f) ? (127.0f / amax) : 0.0f;
            int qi = __float2int_rn(val * inv_d);
            qi = max(-127, min(127, qi));
            const int isum = warp_reduce_sum_i32(qi);
            block_q8_1* dst = out_q8 + row * reps + sb;
            dst->qs[lane] = (int8_t)qi;
            if (lane == 0) dst->ds = make_float2(q_d, q_d * (float)isum);
        }
    }
}

// How much attention every block got that was read for a new token: the largest share that one of the G query heads gave it, with its weight counted
// in. One launch for all layers. Grid: (lists, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void attn_shared_report(
    const uint32_t* __restrict__ offs,
    const float2* __restrict__ mass,
    const float2* __restrict__ total,   // [list][G]
    float* __restrict__ shares,         // [entry]
    int group
) {
    const float2* t = total + (size_t)blockIdx.x * group;
    const int end = (int)offs[blockIdx.x + 1];
    for (int j = (int)offs[blockIdx.x] + threadIdx.x; j < end; j += blockDim.x) {
        float top = 0.0f;
        for (int g = 0; g < group; ++g) {
            const float2 v = mass[(size_t)j * group + g];
            top = fmaxf(top, v.y * expf(v.x - t[g].x) * t[g].y);
        }
        shares[j] = top;
    }
}
