/* i2s_gemv.c - I2_S (1.58-bit ternary) GEMV, AVX2.
 * Weight layout: GGUF I2_S 128-weight / 32-byte blocks.
 *   byte gp (0..31): codes for [gp, gp+32, gp+64, gp+96] in bits [7:6,5:4,3:2,1:0]
 *   code 0,1,2 -> -1,0,+1.  scale f32 at offset n/4.
 * Dot convention: returns sum((code-1)*y_i8) as float; caller scales by w_scale*act_scale.
 */
#include <stdint.h>
#include <stddef.h>
#include <immintrin.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static inline float hsum256_ps(__m256 v){
    __m128 lo=_mm256_castps256_ps128(v), hi=_mm256_extractf128_ps(v,1);
    __m128 s=_mm_add_ps(lo,hi); s=_mm_hadd_ps(s,s); s=_mm_hadd_ps(s,s);
    return _mm_cvtss_f32(s);
}
static inline int hsum256_epi32(__m256i v){
    __m128i lo=_mm256_castsi256_si128(v), hi=_mm256_extracti128_si256(v,1);
    __m128i s=_mm_add_epi32(lo,hi);
    s=_mm_hadd_epi32(s,s); s=_mm_hadd_epi32(s,s);
    return _mm_cvtsi128_si32(s);
}

/* Scalar reference: I2_S row dot int8 activations. n % 128 == 0. */
float i2s_dot_ref(const uint8_t *w, const int8_t *x, int n){
    int sum = 0;
    int nb = n / 128;
    for(int b=0;b<nb;b++){
        const uint8_t *blk = w + b*32;
        for(int gp=0;gp<32;gp++){
            uint8_t byte = blk[gp];
            int c0=(byte>>6)&3, c1=(byte>>4)&3, c2=(byte>>2)&3, c3=byte&3;
            sum += (c0-1) * (int)x[b*128 + gp +  0];
            sum += (c1-1) * (int)x[b*128 + gp + 32];
            sum += (c2-1) * (int)x[b*128 + gp + 64];
            sum += (c3-1) * (int)x[b*128 + gp + 96];
        }
    }
    return (float)sum;
}

/* AVX2: process 128 weights (32 bytes) at a time.
 * Uses maddubs: treats codes {0,1,2} as unsigned, activations as signed int8.
 * result = sum(code*x) - sum(x) = sum((code-1)*x). Caller subtracts sum(x) or
 * we do it here. We do full (code-1) by subtracting sum(x) per call is cheap;
 * but for GEMV sum(x) is constant across rows - pass it in. */
float i2s_dot_avx2(const uint8_t *w, const int8_t *x, int n, int sum_x){
    int nb = n / 128; /* 128 weights per 32 bytes */
    __m256i acc = _mm256_setzero_si256();
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m256i ones16 = _mm256_set1_epi16(1);
    for(int b=0;b<nb;b++){
        const uint8_t *blk = w + b*32;
        const int8_t  *ax  = x + b*128;
        __m256i v = _mm256_loadu_si256((const __m256i*)blk);
        /* extract 4 planes: each 32 bytes -> 32 codes */
        __m256i p0 = _mm256_and_si256(_mm256_srli_epi16(v,6), mask03); /* gp+0  */
        __m256i p1 = _mm256_and_si256(_mm256_srli_epi16(v,4), mask03); /* gp+32 */
        __m256i p2 = _mm256_and_si256(_mm256_srli_epi16(v,2), mask03); /* gp+64 */
        __m256i p3 = _mm256_and_si256(v, mask03);                      /* gp+96 */
        __m256i y0 = _mm256_loadu_si256((const __m256i*)(ax+0));
        __m256i y1 = _mm256_loadu_si256((const __m256i*)(ax+32));
        __m256i y2 = _mm256_loadu_si256((const __m256i*)(ax+64));
        __m256i y3 = _mm256_loadu_si256((const __m256i*)(ax+96));
        /* maddubs: unsigned*signed -> signed 16-bit pairs, horizontal add */
        __m256i d0 = _mm256_maddubs_epi16(p0, y0);
        __m256i d1 = _mm256_maddubs_epi16(p1, y1);
        __m256i d2 = _mm256_maddubs_epi16(p2, y2);
        __m256i d3 = _mm256_maddubs_epi16(p3, y3);
        __m256i d01 = _mm256_add_epi16(d0,d1);
        __m256i d23 = _mm256_add_epi16(d2,d3);
        __m256i d = _mm256_add_epi16(d01,d23);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(d, ones16));
    }
    int sum_code_x = hsum256_epi32(acc);
    /* sum((code-1)*x) = sum(code*x) - sum(x) */
    return (float)(sum_code_x - sum_x);
}

/* GEMV: out[rows] = W[rows,cols] @ x[cols]
 * W is I2_S packed: rows*cols/4 bytes + 32. scale at rows*cols/4.
 * x is int8 activations. sum_x precomputed. out scaled by w_scale. */
void i2s_gemv_avx2(float *out, const uint8_t *w, const int8_t *x,
                   int rows, int cols, int sum_x){
    int bytes_per_row = cols / 4; /* 2 bits per weight */
    /* GGUF I2_S tensor: all rows packed contiguously, then one scale at n/4 */
    float w_scale = *(const float*)(w + (size_t)rows * bytes_per_row);
    #pragma omp parallel for schedule(static) if(rows>64)
    for(int r=0;r<rows;r++){
        const uint8_t *rowp = w + (size_t)r * bytes_per_row;
        float dot = i2s_dot_avx2(rowp, x, cols, sum_x);
        out[r] = dot * w_scale;
    }
}

/* Quantize f32 -> int8 absmax, return sum of quantized values. */
static inline int quantize_absmax_i8(const float *x, int8_t *q, int n){
    float amax = 0.0f;
    for(int i=0;i<n;i++){ float a = x[i]<0?-x[i]:x[i]; if(a>amax) amax=a; }
    float inv = amax < 1e-6f ? 0.0f : 127.0f / amax;
    int sum = 0;
    for(int i=0;i<n;i++){
        int v = (int)(x[i]*inv + (x[i]>=0?0.5f:-0.5f));
        if(v>127) v=127; if(v<-127) v=-127;
        q[i]=(int8_t)v; sum+=v;
    }
    /* store inv in q? no, caller needs amax/127 scale. Use a global? No. */
    /* We return sum; caller can recompute scale cheaply, or we take amax out. */
    return sum;
}

/* GEMV taking f32 activations: quantizes to i8 internally. */
void i2s_gemv_f32_avx2(float *out, const uint8_t *w, const float *x,
                       int rows, int cols, int8_t *scratch){
    float amax = 0.0f;
    for(int i=0;i<cols;i++){ float a=x[i]<0?-x[i]:x[i]; if(a>amax) amax=a; }
    if(amax < 1e-6f){ for(int r=0;r<rows;r++) out[r]=0.0f; return; }
    float inv = 127.0f / amax;
    int sum_x = 0;
    for(int i=0;i<cols;i++){
        int v = (int)(x[i]*inv + (x[i]>=0?0.5f:-0.5f));
        if(v>127) v=127; if(v<-127) v=-127;
        scratch[i]=(int8_t)v; sum_x+=v;
    }
    int bytes_per_row = cols / 4;
    float w_scale = *(const float*)(w + (size_t)rows * bytes_per_row);
    float out_scale = (amax / 127.0f) * w_scale;
    #pragma omp parallel for schedule(static) if(rows>64)
    for(int r=0;r<rows;r++){
        const uint8_t *rowp = w + (size_t)r * bytes_per_row;
        float dot = i2s_dot_avx2(rowp, scratch, cols, sum_x);
        out[r] = dot * out_scale;
    }
}

/* F16 GEMV for LM head: out[rows] = W_f16[rows,cols] @ x_f32[cols] */
void f16_gemv_f32_avx2(float *out, const uint16_t *w, const float *x,
                       int rows, int cols){
    #pragma omp parallel for schedule(static) if(rows>256)
    for(int r=0;r<rows;r++){
        const uint16_t *rowp = w + (size_t)r * cols;
        __m256 acc = _mm256_setzero_ps();
        int c=0;
        for(; c+8<=cols; c+=8){
            __m128i h = _mm_loadu_si128((const __m128i*)(rowp+c));
            __m256 wf = _mm256_cvtph_ps(h);
            __m256 xf = _mm256_loadu_ps(x+c);
            acc = _mm256_fmadd_ps(wf, xf, acc);
        }
        float sum = hsum256_ps(acc);
        for(; c<cols; c++){
            /* scalar f16->f32 fallback */
            uint16_t h=rowp[c];
            uint32_t s=(h&0x8000)<<16, e=(h>>10)&0x1f, m=h&0x3ff;
            uint32_t f;
            if(e==0){ if(m==0) f=s; else { e=1; while(!(m&0x400)){m<<=1;e--;} m&=0x3ff; f=s|((e+127-15)<<23)|(m<<13);} }
            else if(e==31) f=s|0x7f800000|(m<<13);
            else f=s|((e+127-15)<<23)|(m<<13);
            float wf; memcpy(&wf,&f,4);
            sum += wf * x[c];
        }
        out[r]=sum;
    }
}
