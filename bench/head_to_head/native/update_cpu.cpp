// Scalar audit of two FP32 minibatch updates, accumulated in double.
// Layout follows the pinned PufferLib encoder, decoder, recurrent weights.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
using V = std::vector<double>;
using namespace std;
constexpr int B=64, M=32, T=32, H=32, L=4, D=118, N=M*T, A=B*T;
constexpr int DEC=D*H, GRU=DEC+4*H, W=GRU+3*L*H*H;
constexpr double gamma_=0.96761483, lambda_=0.982877254, clip=0.81228894, vfclip=4.97819614;
constexpr double vf=3.46657705, ent=0.00489364704, lr=0.0627130643, mu=0.869982362, maxnorm=1.10759413;
constexpr double abc[5][3]={{4.0848,-6.8946,2.9270},{3.9505,-6.3029,2.6377},
  {3.7418,-5.5913,2.3037},{2.8769,-3.1427,1.2046},{2.8366,-3.0525,1.2012}};

static V readv(const string& file, int n) {
    FILE* f=fopen(file.c_str(),"rb");
    vector<float> x(n);
    assert(f && fread(x.data(),4,n,f)==(size_t)n && fgetc(f)==EOF);
    fclose(f); return V(x.begin(),x.end());
}
static void writev(const string& file, const V& y) {
    FILE* f=fopen(file.c_str(),"wb");
    vector<float> x(y.begin(),y.end());
    assert(f && fwrite(x.data(),4,x.size(),f)==x.size());
    fclose(f);
}
static double sigmoid(double x) {return 1/(1+exp(-x));}
static double dot(const double* a, const double* b, int n) {
    double s=0; for(int i=0;i<n;i++) s+=a[i]*b[i]; return s;
}
static void mm(const double* w, const double* x, double* y, int rows,int cols) {
    for(int i=0;i<rows;i++) y[i]=dot(w+i*cols,x,cols);
}
static void back(const double* w,const double* x,const double* dy,
                 double* dw, double* dx, int rows,int cols) {
    for(int i=0;i<rows;i++) for(int j=0;j<cols;j++) {
        dw[i*cols+j]+=dy[i]*x[j];
        if(dx) dx[j]+=dy[i]*w[i*cols+j];
    }
}
// As in the upstream Muon implementation, form the Gram matrix on the smaller axis.
static void step(V& w,const V& u,int off,int rows,int cols) {
    int n=min(rows,cols), k=max(rows,cols);
    auto index=[&](int i,int j){return off+(rows<=cols?i*k+j:j*n+i);};
    V x(n*k),g(n*n),p(n*n),z(n*k);
    double norm=max(1e-7,sqrt(dot(&u[off],&u[off],rows*cols)));
    for(int i=0;i<n;i++) for(int j=0;j<k;j++) x[i*k+j]=u[index(i,j)]/norm;
    for(auto& a:abc) {
        for(int i=0;i<n;i++) for(int j=0;j<n;j++) g[i*n+j]=dot(&x[i*k],&x[j*k],k);
        for(int i=0;i<n;i++) for(int j=0;j<n;j++)
            p[i*n+j]=(i==j?a[0]:0)+a[1]*g[i*n+j]+a[2]*dot(&g[i*n],&g[j*n],n);
        fill(z.begin(),z.end(),0.);
        for(int i=0;i<n;i++) for(int l=0;l<n;l++) for(int j=0;j<k;j++)
            z[i*k+j]+=p[i*n+l]*x[l*k+j];
        x.swap(z);
    }
    double rate=lr*sqrt(max(1.,(double)rows/cols));
    for(int i=0;i<n;i++) for(int j=0;j<k;j++) w[index(i,j)]-=rate*x[i*k+j];
}

struct Target {V adv=V(N),ret=V(N);};
static double loss(const V& batch,int offset,const V& w, V& dw,Target& target,bool freeze) {
    const double *obs=batch.data(), *action=obs+A*D, *old_lp=action+A, *old_v=old_lp+A,
                 *rew=old_v+A, *term=rew+A;
    V x((L+1)*N*H),state(L*N*H),pre(L*N*H*3),y(N*4),dx(x.size());
    double total=0;
    for(int b=0;b<M;b++) {
        for(int t=0;t<T;t++) {
            int i=b*T+t, e=t*B+b+offset;
            mm(w.data(),obs+e*D,&x[i*H],H,D);
            for(int l=0;l<L;l++) {
                int o=(l*N+i)*H;
                double *v=&pre[o*3];
                mm(&w[GRU+l*3*H*H],&x[o],v,3*H,H);
                for(int h=0;h<H;h++) {
                    double prev=t && !term[e]?state[o-H+h]:0, c=v[h]>=0?v[h]+.5:sigmoid(v[h]),
                        z=sigmoid(v[H+h]), s=sigmoid(v[2*H+h]);
                    state[o+h]=(1-z)*prev+z*c;
                    x[o+N*H+h]=s*state[o+h]+(1-s)*x[o+h];
                }
            }
            mm(&w[DEC],&x[(L*N+i)*H],&y[i*4],4,H);
        }
        if(!freeze) {
            double last=0;
            for(int t=T-1;t>=0;t--) {
                int i=b*T+t,e=t*B+b+offset;
                if(t<T-1) last=clamp(rew[e+B],-1.,1.)-y[i*4+3]+
                    gamma_*(1-term[e+B])*(y[(i+1)*4+3]+lambda_*last);
                target.adv[i]=last;
                target.ret[i]=last+y[i*4+3];
            }
        }
        double carry[L][H]={};
        for(int t=T-1;t>=0;t--) {
            int i=b*T+t, e=t*B+b+offset, act=(int)action[e];
            const double* logits=&y[i*4];
            double prob[3],entropy=0,den=0;
            for(int j=0;j<3;j++) den+=prob[j]=exp(logits[j]);
            for(double& q:prob) {q/=den; entropy-=q*log(q);}
            double ratio=prob[act]*exp(-old_lp[e]), adv=target.adv[i];
            double pg=-adv*ratio, pgc=-adv*clamp(ratio,1-clip,1+clip);
            double dlp=pgc>pg?0:pg;
            double diff=logits[3]-target.ret[i];
            double clipped=old_v[e]+clamp(logits[3]-old_v[e],-vfclip,vfclip)-target.ret[i];
            // Avoid an artificial clipped tie from adding/subtracting old_v in double.
            bool vc=abs(logits[3]-old_v[e])>vfclip && clipped*clipped>diff*diff;
            double dy[4];
            for(int j=0;j<3;j++)
                dy[j]=(dlp*((j==act)-prob[j])+ent*prob[j]*(log(prob[j])+entropy))/N;
            dy[3]=(vc?0:vf*diff)/N;
            total+=(max(pg,pgc)+.5*vf*(vc?clipped*clipped:diff*diff)-ent*entropy)/N;
            int last=(L*N+i)*H;
            back(&w[DEC],&x[last],dy,&dw[DEC],&dx[last],4,H);
            for(int l=L-1;l>=0;l--) {
                int o=(l*N+i)*H, a=GRU+l*3*H*H;
                double* v=&pre[o*3];
                double dv[3*H];
                for(int h=0;h<H;h++) {
                    double prev=t && !term[e]?state[o-H+h]:0, c=v[h]>=0?v[h]+.5:sigmoid(v[h]),
                        z=sigmoid(v[H+h]), s=sigmoid(v[2*H+h]), d=dx[o+N*H+h];
                    double dh=d*s+carry[l][h];
                    dv[h]=dh*z*(v[h]>=0 ? 1 : c*(1-c));
                    dv[H+h]=dh*(c-prev)*z*(1-z);
                    dv[2*H+h]=d*(state[o+h]-x[o+h])*s*(1-s);
                    dx[o+h]+=d*(1-s);
                    carry[l][h]=!term[e]?(1-z)*dh:0;
                }
                back(&w[a],&x[o],dv,&dw[a],&dx[o],3*H,H);
            }
            back(w.data(),obs+e*D,&dx[i*H],dw.data(),nullptr,H,D);
        }
    }
    return total;
}

int main(int argc,char** argv) {
    assert(argc==2);
    string dir=string(argv[1])+"/";
    V batch=readv(dir+"batch.f32",A*(D+5)),w=readv(dir+"before.f32",W),mom(W);
    printf("[");
    for(int mb=0;mb<2;mb++) {
        V grad(W),update(W);
        Target target;
        double objective=loss(batch,mb*M,w,grad,target,false);
        // Finite difference with fixed, detached GAE targets.
        V plus=w,minus=w,direction(W),tmp(W);
        double epsilon=1e-7;
        for(int i=0;i<W;i++) {
            direction[i]=sin(i*0.5317)/sqrt(W);
            plus[i]+=epsilon*direction[i]; minus[i]-=epsilon*direction[i];
        }
        double numerical=(loss(batch,mb*M,plus,tmp,target,true)-loss(batch,mb*M,minus,tmp,target,true))/(2*epsilon);
        double analytic=dot(direction.data(),grad.data(),W);
        double norm=sqrt(dot(grad.data(),grad.data(),W)),factor=min(1.,maxnorm/(norm+1e-6));
        printf("%s{\"loss\":%.12g,\"grad_norm\":%.12g,\"clip_scale\":%.12g,"
               "\"directional_analytic\":%.12g,\"directional_numerical\":%.12g}",
               mb?",":"",objective,norm,factor,analytic,numerical);
        for(int i=0;i<W;i++) {
            double g=grad[i]*factor;
            mom[i]=mu*mom[i]+g;
            update[i]=g+mu*mom[i];
        }
        step(w,update,0,H,D);
        step(w,update,DEC,4,H);
        for(int l=0;l<L;l++) step(w,update,GRU+l*3*H*H,3*H,H);
    }
    printf("]\n");
    writev(dir+"ref_after.f32",w);
    writev(dir+"ref_momentum.f32",mom);
}
