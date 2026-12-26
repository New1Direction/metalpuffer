// A branched, asymmetric floating body. No contacts or time integration.
#include <cstdio>
#include "xpbd3.h"

int main() {
    X3Model m;
    x3init(m,true,0.55f);
    x3capsule(m,0,x3v(0,0,0.15f),x3unit(2),0.15f,0.1f,5.f);
    int a = x3link(m,0,x3v(0,0.1f,0));
    x3axis(m,x3unit(0),-1,1,0.01f);
    x3axis(m,x3unit(1),-1,1,0.01f);
    x3axis(m,x3unit(2),-1,1,0.01f);
    x3capsule(m,a,x3v(0,0,-0.2f),x3unit(2),0.2f,0.05f,2.f);
    int b = x3link(m,a,x3v(0,0,-0.4f));
    x3axis(m,x3unit(1),-1,1,0.01f);
    x3capsule(m,b,x3v(0,0,-0.16f),x3unit(2),0.16f,0.04f,1.2f);
    int c = x3link(m,0,x3v(0,-0.1f,0));
    x3axis(m,x3unit(0),-1,1,0.01f);
    x3capsule(m,c,x3v(0.2f,0,0),x3unit(0),0.2f,0.06f,1.5f);
    if (m.invalid || m.n != 11) return 1;

    X3State s = {x3v(0,0,3), x3identity(),
                 {0,0,0,0,0,0, 0.3f,-0.5f,0.2f,0.4f,-0.3f},
                 {0.2f,-0.3f,0.6f,0.8f,0.5f,-0.2f, 0.6f,-0.4f,0.7f,-0.4f,0.1f}};
    float rhs[X3_DOF] = {0,0,0,0,0,0, 2.f,-1.5f,0.25f,1.2f,-0.45f};
    X3Motion k;
    X3Factor f;
    x3forward(m,s,k);
    if (!x3factor(m,k,f,rhs)) return 1;
    x3solve(m,f,rhs);
    for (int i = 0; i < m.n; ++i) std::printf("%.9g\n",rhs[i]);
}
