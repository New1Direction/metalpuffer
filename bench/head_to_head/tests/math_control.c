// Explanatory CPU-only control. This is NOT linked by the benchmark runner.
// Compare a binary64 evaluation rounded to binary32 with the canonical macOS
// sinf/cosf at every binary32 magnitude in [2^-13,4). No replay files, game
// definitions, actions, weights or environment states enter this calculation.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { BEGIN_BITS=0x39000000u, END_BITS=0x40800000u, BLOCK=8192 };
typedef struct {uint32_t arg; float s, c;} Point;
_Static_assert(sizeof(Point)==12, "table layout");
static void check(int ok) {if (!ok) abort();}
static uint32_t bits(float f) {uint32_t n; memcpy(&n,&f,4); return n;}
static float value(uint32_t n) {float f; memcpy(&f,&n,4); return f;}

#ifndef RECORD
static Point *points;
static size_t count;
static void load(void) {
    FILE *file=fopen("rounding.bin","rb");
    check(file!=NULL && !fseek(file,0,SEEK_END));
    long size=ftell(file);
    check(size>=0 && size%12==0);
    count=(size_t)size/12;
    rewind(file);
    points=(Point*)malloc((size_t)size);
    check(points && fread(points,sizeof(Point),count,file)==count);
    check(!fclose(file));
    for(size_t i=0;i<count;++i)
        check(points[i].arg>=BEGIN_BITS && points[i].arg<END_BITS &&
              (!i || points[i-1].arg<points[i].arg));
}
static const Point *exception(uint32_t key) {
    if(!points) load();
    size_t lo=0,hi=count;
    while(lo<hi) {
        size_t mid=lo+(hi-lo)/2;
        if(points[mid].arg<key) lo=mid+1;
        else hi=mid;
    }
    return lo<count && points[lo].arg==key ? points+lo : NULL;
}
static float control(float x,int is_cosine) {
    uint32_t key=bits(x)&0x7fffffffu;
    if(key<BEGIN_BITS) return is_cosine ? 1.0f : x;
    check(key<END_BITS);
    const Point *p=exception(key);
    double a=value(key);
    if(is_cosine) return p ? p->c : (float)cos(a);
    float y=p ? p->s : (float)sin(a);
    return x<0 ? -y : y;
}
float __wrap_sinf(float x) {return control(x,0);}
float __wrap_cosf(float x) {return control(x,1);}
#endif

#ifdef STREAM
int main(void) {
    check(bits(0x1p-13f)==BEGIN_BITS && bits(4.0f)==END_BITS);
    float pairs[BLOCK*2];
#ifdef RECORD
    FILE *file=fopen("rounding.bin","wb");
    check(file!=NULL);
    long ns=0,nc=0,both=0;
#else
    load();
    size_t next=0;
#endif
    for(uint32_t i=BEGIN_BITS;i<END_BITS;++i) {
        float x=value(i);
        float s=(float)sin((double)x), c=(float)cos((double)x);
#ifdef RECORD
        float a=sinf(x), b=cosf(x);
        check(sinf(-x)==-a && cosf(-x)==b);
        ns+=s!=a; nc+=c!=b;
        if(s!=a || c!=b) {
            Point p={i,a,b};
            check(fwrite(&p,sizeof p,1,file)==1);
            ++both;
        }
        s=a;c=b;
#else
        if(next<count && points[next].arg==i) {
            s=points[next].s;c=points[next].c;
            ++next;
        }
#endif
        int slot=i%BLOCK;
        pairs[2*slot]=s;pairs[2*slot+1]=c;
        if(slot==BLOCK-1) check(fwrite(pairs,sizeof pairs,1,stdout)==1);
    }
#ifdef RECORD
    check(!fclose(file));
    fprintf(stderr,"canonical inputs %u, sine exceptions %ld, cosine exceptions %ld, entries %ld\n",
            END_BITS-BEGIN_BITS,ns,nc,both);
#else
    check(next==count);
    fprintf(stderr,"test inputs %u, entries %zu\n",END_BITS-BEGIN_BITS,count);
#endif
    return fflush(stdout)!=0;
}
#endif
