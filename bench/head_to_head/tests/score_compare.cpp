// Compare two CPU inference traces on the identical archived observations.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
static void check(bool x) { if (!x) std::abort(); }
struct Errors {
    long n=0,changed=0,first=-1;
    double max_abs=0,sum_abs=0;
    void add(float a, float b) {
        check(std::isfinite(a) && std::isfinite(b));
        double d=std::abs((double)a-b);
        if (d!=0) {
            if (changed==0) first=n;
            ++changed;
        }
        ++n;
        sum_abs+=d;
        max_abs=std::max(max_abs,d);
    }
    void print() const {
        printf("{\"n\":%ld,\"changed\":%ld,\"first_scalar\":%ld,\"mean_abs\":%.12g,\"max_abs\":%.12g}",
        n,changed,first,sum_abs/n,max_abs);
    }
};
int main(int argc,char** argv) {
    check(argc==4);
    FILE* mac=fopen(argv[1],"rb");
    FILE* test=fopen(argv[2],"rb");
    int layers=atoi(argv[3]);
    check(mac && test && layers>=1 && layers<=5);
    int n=64*(3+32*layers);
    std::vector<float> a(n),b(n);
    int32_t u[128],v[128];
    int greedy=0,sampled=0;
    Errors logits,hidden;
    for(int t=0;t<64;++t) {
        check(fread(a.data(),4,n,mac)==(size_t)n && fread(b.data(),4,n,test)==(size_t)n);
        check(fread(u,4,128,mac)==128 && fread(v,4,128,test)==128);
        for(int i=0;i<n;++i) (i<192?logits:hidden).add(a[i],b[i]);
        for(int i=0;i<128;++i) {
            check(u[i]>=0 && u[i]<3 && v[i]>=0 && v[i]<3);
            (i<64 ? greedy : sampled) += u[i]!=v[i];
        }
    }
    check(fgetc(mac)==EOF && fgetc(test)==EOF);
    printf("{\"decisions\":4096,\"greedy\":%d,\"sampled\":%d,\"logits\":",greedy,sampled);
    logits.print();
    printf(",\"hidden\":");
    hidden.print();
    puts("}");
    fclose(mac);
    fclose(test);
}
