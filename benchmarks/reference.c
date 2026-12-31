#include <stdio.h>
#include <time.h>
#include <string.h>
#include <stdint.h>
enum { N=8, M=512, B=512, SIZE=N*M*B };
static double input[SIZE], buf[SIZE];
static uint64_t ns(void){
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
static void transform(const double *restrict mean,const double *restrict l,double *restrict z){
    for(int i=N-1;i>=0;i--){
        double *row=z+i*M;
        for(int j=0;j<M;j++) row[j]=mean[i]+l[i*N+i]*row[j];
        for(int k=0;k<i;k++)
            for(int j=0;j<M;j++) row[j]+=l[i*N+k]*z[k*M+j];
    }
}
int main(void){
    double mean[N],l[N*N];
    for(int i=0;i<N;i++)mean[i]=i/8.;
    for(int i=0;i<N*N;i++)l[i]=i/N==i%N?1.:(1+i%N)/32.;
    for(int i=0;i<SIZE;i++)input[i]=(i*73%1021-510.)/256.;
    for(int r=0;r<13;r++){
        memcpy(buf,input,sizeof buf);
        uint64_t start=ns();
        for(int i=0;i<B;i++)transform(mean,l,buf+i*N*M);
        uint64_t elapsed=ns()-start;
        double sum=0;
        for(int i=0;i<SIZE;i++)sum+=buf[i]*buf[i];
        if(r>=2)printf("%llu %.17g\n",(unsigned long long)elapsed,sum);
    }
}
