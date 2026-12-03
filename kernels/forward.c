#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
#include <immintrin.h>

void i2s_gemv_f32_avx2(float *out, const uint8_t *w, const float *x,
                       int rows, int cols, int8_t *scratch);
void f16_gemv_f32_avx2(float *out, const uint16_t *w, const float *x,
                       int rows, int cols);

typedef struct {
    uint8_t *wq,*wk,*wv,*wo,*ffn_gate,*ffn_up,*ffn_down;
    float *attn_norm,*attn_sub_norm,*ffn_norm,*ffn_sub_norm;
} BitNetLayer;

typedef struct {
    int dim,n_layers,n_heads,n_kv_heads,ffn_dim,head_dim,vocab;
    float eps;
    uint16_t *tok_embd_f16;
    float *output_norm;
    BitNetLayer *layers;
    float *cache_k; /* [n_layers, max_seq, kv_dim] */
    float *cache_v;
    float *cos, *sin; /* [max_seq, head_dim/2] */
    int max_seq;
} BitNet;

static inline float hsum_ps(__m256 v){
    __m128 lo=_mm256_castps256_ps128(v), hi=_mm256_extractf128_ps(v,1);
    __m128 s=_mm_add_ps(lo,hi); s=_mm_hadd_ps(s,s); s=_mm_hadd_ps(s,s);
    return _mm_cvtss_f32(s);
}

static void rmsnorm(float *o, const float *x, const float *w, int n, float eps){
    float ss=0.0f;
    for(int i=0;i<n;i++) ss += x[i]*x[i];
    float inv = 1.0f/sqrtf(ss/(float)n + eps);
    for(int i=0;i<n;i++) o[i] = w[i]*x[i]*inv;
}

static void rope(float *x, const float *cos, const float *sin, int pos, int n_heads, int hd){
    const float *c = cos + pos*(hd/2);
    const float *s = sin + pos*(hd/2);
    for(int h=0;h<n_heads;h++){
        float *p = x + h*hd;
        for(int i=0;i<hd/2;i++){
            float x1=p[i], x2=p[i+hd/2];
            p[i]      = x1*c[i] - x2*s[i];
            p[i+hd/2] = x2*c[i] + x1*s[i];
        }
    }
}

void bitnet_forward(BitNet *m, int tok, int pos,
                    float *x, float *xn, float *q, float *k, float *v,
                    float *attn_out, float *ffn_gate, float *ffn_up, float *ffn_down,
                    float *logits, int8_t *scratch){
    int dim=m->dim, hd=m->head_dim, kv_dim=m->n_kv_heads*hd;
    int group=m->n_heads/m->n_kv_heads;
    float attn_scale=1.0f/sqrtf((float)hd);

    /* embedding lookup f16->f32 */
    const uint16_t *er = m->tok_embd_f16 + (size_t)tok*dim;
    for(int i=0;i<dim;i++){
        uint16_t hh=er[i]; uint32_t sg=(hh&0x8000)<<16,e=(hh>>10)&0x1f,mn=hh&0x3ff,fv;
        if(e==0){ if(mn==0)fv=sg; else{e=1;while(!(mn&0x400)){mn<<=1;e--;} mn&=0x3ff; fv=sg|((e+127-15)<<23)|(mn<<13);} }
        else if(e==31) fv=sg|0x7f800000|(mn<<13);
        else fv=sg|((e+127-15)<<23)|(mn<<13);
        memcpy(&x[i],&fv,4);
    }

    float scores[4096];
    float attn_tmp_local[8192]; /* enough for n_heads*hd */
    float *attn_tmp = attn_tmp_local;

    for(int il=0;il<m->n_layers;il++){
        BitNetLayer *L=&m->layers[il];
        /* attention */
        rmsnorm(xn,x,L->attn_norm,dim,m->eps);
        i2s_gemv_f32_avx2(q, L->wq, xn, m->n_heads*hd, dim, scratch);
        i2s_gemv_f32_avx2(k, L->wk, xn, kv_dim, dim, scratch);
        i2s_gemv_f32_avx2(v, L->wv, xn, kv_dim, dim, scratch);
        rope(q,m->cos,m->sin,pos,m->n_heads,hd);
        rope(k,m->cos,m->sin,pos,m->n_kv_heads,hd);
        float *ck=m->cache_k + ((size_t)il*m->max_seq+pos)*kv_dim;
        float *cvp=m->cache_v + ((size_t)il*m->max_seq+pos)*kv_dim;
        memcpy(ck,k,kv_dim*sizeof(float));
        memcpy(cvp,v,kv_dim*sizeof(float));

        /* GQA attention */
        memset(attn_tmp,0,(size_t)m->n_heads*hd*sizeof(float));
        for(int h=0;h<m->n_heads;h++){
            int kvh=h/group;
            const float *qh=q+h*hd;
            float maxs=-1e30f;
            for(int t=0;t<=pos;t++){
                const float *kt=m->cache_k+((size_t)il*m->max_seq+t)*kv_dim+kvh*hd;
                __m256 acc=_mm256_setzero_ps();
                for(int d=0;d<hd;d+=8) acc=_mm256_fmadd_ps(_mm256_loadu_ps(qh+d),_mm256_loadu_ps(kt+d),acc);
                float dot=hsum_ps(acc)*attn_scale;
                scores[t]=dot;
                if(dot>maxs) maxs=dot;
            }
            float sum=0.0f;
            for(int t=0;t<=pos;t++){ scores[t]=expf(scores[t]-maxs); sum+=scores[t]; }
            float inv_sum=1.0f/sum;
            float *ao=attn_tmp+h*hd;
            for(int t=0;t<=pos;t++){
                __m256 wv=_mm256_set1_ps(scores[t]*inv_sum);
                const float *vt=m->cache_v+((size_t)il*m->max_seq+t)*kv_dim+kvh*hd;
                for(int d=0;d<hd;d+=8) _mm256_storeu_ps(ao+d,_mm256_fmadd_ps(wv,_mm256_loadu_ps(vt+d),_mm256_loadu_ps(ao+d)));
            }
        }
        rmsnorm(attn_tmp,attn_tmp,L->attn_sub_norm,dim,m->eps);
        i2s_gemv_f32_avx2(attn_out, L->wo, attn_tmp, dim, dim, scratch);
        for(int i=0;i<dim;i++) x[i]+=attn_out[i];

        /* FFN */
        rmsnorm(xn,x,L->ffn_norm,dim,m->eps);
        i2s_gemv_f32_avx2(ffn_gate, L->ffn_gate, xn, m->ffn_dim, dim, scratch);
        i2s_gemv_f32_avx2(ffn_up,   L->ffn_up,   xn, m->ffn_dim, dim, scratch);
        for(int i=0;i<m->ffn_dim;i++){ float g=ffn_gate[i]; g=g>0?g:0; ffn_gate[i]=g*g*ffn_up[i]; }
        rmsnorm(ffn_gate,ffn_gate,L->ffn_sub_norm,m->ffn_dim,m->eps);
        i2s_gemv_f32_avx2(ffn_down, L->ffn_down, ffn_gate, dim, m->ffn_dim, scratch);
        for(int i=0;i<dim;i++) x[i]+=ffn_down[i];
    }

    rmsnorm(xn,x,m->output_norm,dim,m->eps);
    f16_gemv_f32_avx2(logits,m->tok_embd_f16,xn,m->vocab,dim);
}

int bitnet_generate_greedy(BitNet *m, const int *prompt, int n_prompt, int *out, int max_new, int eos_id,
                           float *x, float *xn, float *q, float *k, float *v,
                           float *attn_out, float *ffn_gate, float *ffn_up, float *ffn_down,
                           float *logits, int8_t *scratch){
    int pos=0;
    for(int i=0;i<n_prompt;i++){
        bitnet_forward(m,prompt[i],pos,x,xn,q,k,v,attn_out,ffn_gate,ffn_up,ffn_down,logits,scratch);
        pos++;
    }
    int n=0;
    for(int i=0;i<max_new;i++){
        int best=0; float bv=logits[0];
        for(int j=1;j<m->vocab;j++){ if(logits[j]>bv){bv=logits[j];best=j;} }
        if(best==eos_id) break;
        out[n++]=best;
        bitnet_forward(m,best,pos,x,xn,q,k,v,attn_out,ffn_gate,ffn_up,ffn_down,logits,scratch);
        pos++;
    }
    return n;
}
