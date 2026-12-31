#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

// Same tiled replicate-major reductions, double precision and FMA as Rust.
static int cs(size_t n, size_t m, size_t b, const double *restrict t,
              const double *restrict y, double *restrict out) {
    double center = 0, ss = 0;
    for (size_t i = 0; i < m; i++) center += t[i];
    center /= m;
    for (size_t i = 0; i < m; i++) ss += (t[i]-center)*(t[i]-center);
    ss *= n;
    enum { T = 512 };
    for (size_t k = 0; k < b; k += T) {
        size_t w = b-k < T ? b-k : T;
        double sum[T]={0}, group[T]={0}, total[T]={0}, trend[T]={0};
        for (size_t s = 0; s < n; s++) {
            if (m==4) {
                const double *a=y+4*s*b+k, *c=a+b, *d=c+b, *e=d+b;
                for (size_t j=0; j<w; j++) {
                    double z=y[k+j];
                    double v0=a[j]-z, v1=c[j]-z, v2=d[j]-z, v3=e[j]-z;
                    double sub=v0+v1+v2+v3;
                    sum[j]+=sub;
                    group[j]=fma(sub,sub,group[j]);
                    total[j]=fma(v3,v3,fma(v2,v2,fma(v1,v1,fma(v0,v0,total[j]))));
                    trend[j]=fma(t[3]-center,v3,fma(t[2]-center,v2,
                              fma(t[1]-center,v1,fma(t[0]-center,v0,trend[j]))));
                }
                continue;
            }
            double sub[T]={0};
            for (size_t i = 0; i < m; i++) {
                const double *row = y + (s*m+i)*b + k;
                double x = t[i]-center;
                for (size_t j = 0; j < w; j++) {
                    double z = row[j]-y[k+j];
                    sub[j] += z;
                    total[j] = fma(z,z,total[j]);
                    trend[j] = fma(x,z,trend[j]);
                }
            }
            for (size_t j = 0; j < w; j++) {
                sum[j] += sub[j];
                group[j] = fma(sub[j],sub[j],group[j]);
            }
        }
        for (size_t j = 0; j < w; j++) {
            double mean=sum[j]/(n*m), slope=trend[j]/ss, a=group[j]/m;
            double *v=out+4*(k+j);
            v[0]=y[k+j]+mean-slope*center;
            v[1]=slope;
            v[2]=(total[j]-a-slope*trend[j])/(n*(m-1)-1);
            v[3]=(a-sum[j]*mean)/(n-1);
            if (!(v[2]>0 && v[3]>0)) return 0;
            for (int i=0; i<4; i++) if (!isfinite(v[i])) return 0;
        }
    }
    return 1;
}

static int ancova(size_t n0, size_t n1, size_t b, const double *restrict data,
                  double *restrict out) {
    const size_t n[2]={n0,n1};
    const double *arms[2]={data,data+2*n0*b};
    enum { T = 128 };
    for (size_t k=0; k<b; k+=T) {
        size_t w=b-k<T ? b-k : T;
        double mx[2][T]={{0}}, my[2][T]={{0}}, xx[T]={0}, xy[T]={0};
        double slope[T], adj[T], var[T]={0};
        for (int a=0; a<2; a++) {
            for (size_t i=0; i<n[a]; i++) {
                const double *x=arms[a]+2*i*b+k, *y=x+b;
                for (size_t j=0; j<w; j++) {
                    mx[a][j]+=x[j];
                    my[a][j]+=y[j];
                }
            }
            for (size_t j=0; j<w; j++) {
                mx[a][j]/=n[a];
                my[a][j]/=n[a];
            }
            for (size_t i=0; i<n[a]; i++) {
                const double *x=arms[a]+2*i*b+k, *y=x+b;
                for (size_t j=0; j<w; j++) {
                    double u=x[j]-mx[a][j];
                    xx[j]=fma(u,u,xx[j]);
                    xy[j]=fma(u,y[j]-my[a][j],xy[j]);
                }
            }
        }
        for (size_t j=0; j<w; j++) {
            double dx=mx[1][j]-mx[0][j];
            xx[j]=1/xx[j];
            slope[j]=xy[j]*xx[j];
            adj[j]=dx*xx[j];
            out[2*(k+j)]=my[1][j]-my[0][j]-dx*slope[j];
        }
        for (int a=0; a<2; a++) {
            double inv=1./n[a], sign=a ? inv : -inv;
            for (size_t i=0; i<n[a]; i++) {
                const double *x=arms[a]+2*i*b+k, *y=x+b;
                for (size_t j=0; j<w; j++) {
                    double u=x[j]-mx[a][j], e=y[j]-my[a][j]-slope[j]*u;
                    double weight=sign-adj[j]*u, d=1.-inv-u*u*xx[j];
                    double z=e*weight/d;
                    var[j]=d<=1e-12 ? NAN : fma(z,z,var[j]);
                }
            }
        }
        for (size_t j=0; j<w; j++) {
            if (!isfinite(out[2*(k+j)]) || !isfinite(var[j])) return 0;
            out[2*(k+j)+1]=var[j];
        }
    }
    return 1;
}

int main(int argc, char **argv) {
    if (argc!=5) return 1;
    int panel=!strcmp(argv[1],"cs");
    size_t b=strtoul(argv[2],NULL,10), n=strtoul(argv[3],NULL,10), m=strtoul(argv[4],NULL,10);
    size_t count=panel ? m*(1+n*b) : 2*(n+m)*b;
    size_t size=panel ? 4*b : 2*b;
    double *input=malloc(count*sizeof(double)), *out=malloc(size*sizeof(double));
    if (!input || !out || fread(input,sizeof(double),count,stdin)!=count) return 1;
    for (int r=0; r<11; r++) {
        uint64_t start=ns();
        int ok=panel ? cs(n,m,b,input,input+m,out) : ancova(n,m,b,input,out);
        __asm__ volatile("" : : "r"(out) : "memory");
        uint64_t elapsed=ns()-start;
        if (!ok) return 1;
        if (r>=2) {
            fwrite(&elapsed,sizeof elapsed,1,stdout);
            fwrite(out,sizeof(double),size,stdout);
        }
    }
    free(input);
    free(out);
    return 0;
}
