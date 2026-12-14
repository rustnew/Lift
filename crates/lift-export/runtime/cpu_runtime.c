/* Reference CPU kernels for LIFT's checked LLVM ABI. No GPU dependency.
 * Inputs/output are contiguous and non-overlapping; sizes are validated by
 * the exporter. This file owns no memory. The generated function allocates
 * and frees its arena and copies the actual returned SSA value to output.
 * Build: clang model.ll cpu_runtime.c caller.c -lm -o model
 */
#include <stdint.h>
#include <math.h>

#define KERNELS(T, S, EXP, TANH) \
void lift_rt_binary_##S(const T *a, const T *b, T *out, uint64_t n, uint64_t bn, int32_t op) { \
    for (uint64_t i=0; i<n; ++i) { \
        T x=a[i], y=b[i%bn]; \
        switch(op) {case 0: out[i]=x+y; break; case 1: out[i]=x-y; break; case 2: out[i]=x*y; break; default: out[i]=x/y;} \
    } \
} \
void lift_rt_unary_##S(const T *a, T *out, uint64_t n, uint64_t width, int32_t op) { \
    if (op==5) { \
        for (uint64_t base=0; base<n; base+=width) { \
            T maximum=a[base], sum=0; \
            for (uint64_t j=1;j<width;++j) if(a[base+j]>maximum) maximum=a[base+j]; \
            for (uint64_t j=0;j<width;++j) {out[base+j]=EXP(a[base+j]-maximum);sum+=out[base+j];} \
            for (uint64_t j=0;j<width;++j) out[base+j]/=sum; \
        } return; \
    } \
    for(uint64_t i=0;i<n;++i) { \
        T x=a[i]; \
        switch(op) {case 0: out[i]=isnan(x)?x:(x>0?x:0); break; case 1: out[i]=-x;break;case 2:out[i]=1/(1+EXP(-x));break;case 3:out[i]=TANH(x);break;default:out[i]=x/(1+EXP(-x));} \
    } \
} \
void lift_rt_matmul_##S(const T *a,const T *b,T *out,uint64_t m,uint64_t n,uint64_t k) { \
    for(uint64_t i=0;i<m;++i) for(uint64_t j=0;j<n;++j) { \
        T sum=0; for(uint64_t p=0;p<k;++p) sum+=a[i*k+p]*b[p*n+j];out[i*n+j]=sum; \
    } \
}
KERNELS(float,f32,expf,tanhf)
KERNELS(double,f64,exp,tanh)
