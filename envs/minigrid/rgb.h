#pragma once
#ifndef __METAL_VERSION__
#include "observe.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <vector>
#endif

namespace mg {

// MiniGrid's RGB wrappers use eight pixels per tile and a 3x3 subpixel
// grid. Cache procedural tiles once. A tile address is a lossless 16-bit
// reference into the byte atlas, including illumination and orientation.
enum { Pixels = 8, TileBytes = Pixels*Pixels*3, AtlasRows = 12*6*5*2 };

inline ushort picture(int object, int facing, bool light) {
    int group = kind(object);
    if (group == Door) group = state(object) == Open ? Door : 9+state(object);
    if (group == Unseen) group = Empty;
    return ushort(((group*6+color(object))*5 + facing+1)*2 + int(light));
}

inline ushort viewPicture(MG_LOCAL const ushort* view, int i) {
    return picture(view[i], i == 45 ? 3 : -1, view[i] != Unseen);
}

inline ushort worldPicture(Spec s, MG_GLOBAL const World& g, MG_LOCAL const ushort* view,
                           int i, bool highlight = true) {
    int x = i%s.w-g.x, y = i/s.w-g.y;
    int a = dx(g.dir), b = dy(g.dir);
    int u = 3-b*x+a*y, v = 6-a*x-b*y;
    bool light = highlight && uint(u) < 7 && uint(v) < 7 && view[7*v+u] != Unseen;
    return picture(g.cells[i],(x == 0 && y == 0) ? g.dir : -1,light);
}

#ifndef __METAL_VERSION__
using RGB = std::array<int,3>;
inline constexpr RGB palette[6] = {
    {255,0,0}, {0,255,0}, {0,0,255}, {112,39,195}, {255,255,0}, {100,100,100}
};

inline RGB subpixel(int k, int c, int dir, bool lit, double x, double y) {
    auto circle = [=](double u, double v, double r) {
        return (x-u)*(x-u)+(y-v)*(y-v) <= r*r;
    };
    auto box = [=](double a, double b, double lo, double hi) {
        return x >= a && x <= b && y >= lo && y <= hi;
    };
    auto inset = [=](double d) { return box(d,1-d,d,1-d); };
    const RGB black{}, ink = palette[c];
    RGB p = x <= .031 || y <= .031 ? palette[Grey] : black;
    switch (k) {
    case Wall: case Goal: p = ink; break;
    case Floor:
        if (inset(.031)) for (int j = 0; j < 3; ++j) p[j] = ink[j]/2;
        break;
    case Lava:
        p = {255,128,0};
        for (int row = 0; row < 3; ++row) for (int i = 0; i < 4; ++i) {
            double u = x-(.1+i*.2), v = y-(.3+.2*row+.1*(i%2));
            double d = (i%2) ? -.1 : .1;
            double t = std::clamp((u*.2+v*d)/.05,0.,1.);
            u -= t*.2;
            v -= t*d;
            if (u*u+v*v <= .0009) p = black;
        }
        break;
    case Key:
        if (box(.50,.63,.31,.88) || box(.38,.50,.59,.66) || box(.38,.50,.81,.88) ||
            circle(.56,.28,.190)) p = ink;
        if (circle(.56,.28,.064)) p = black;
        break;
    case Ball:
        if (circle(.5,.5,.31)) p = ink;
        break;
    case Box:
        if (inset(.12)) p = inset(.18) ? black : ink;
        if (box(.16,.84,.47,.53)) p = ink;
        break;
    case Door: // open
        if (x >= .88) p = box(.92,.96,.04,.96) ? black : ink;
        break;
    case 10: // closed
        p = !inset(.04) || (inset(.08) && !inset(.12)) || circle(.75,.5,.08) ? ink : black;
        break;
    case 11: // locked
        p = ink;
        if (inset(.06) && !box(.52,.75,.50,.56)) for (int& v : p) v = int(.45*v);
        break;
    }
    if (dir >= 0) {
        double longitudinal = (x-.5)*dx(dir)+(y-.5)*dy(dir);
        double lateral = (y-.5)*dx(dir)-(x-.5)*dy(dir);
        if (longitudinal >= -.38 && .75*std::abs(lateral) <= .31*(.37-longitudinal))
            p = palette[Red];
    }
    if (lit) for (int& v : p) v = int(v+.30*(255-v));
    return p;
}

using Atlas = std::vector<unsigned char>;
inline Atlas makeAtlas() {
    Atlas pixels(AtlasRows*TileBytes);
    for (int key = 0; key < AtlasRows; ++key) {
        for (int j = 0; j < Pixels*Pixels; ++j) {
            double mean[3]{};
            for (int sy = 0; sy < 3; ++sy) {
                RGB row{};
                for (int sx = 0; sx < 3; ++sx) {
                    double x = (3*(j%Pixels)+sx+.5)/(3*Pixels);
                    double y = (3*(j/Pixels)+sy+.5)/(3*Pixels);
                    auto p = subpixel(key/60,key/10%6,key/2%5-1,key%2,x,y);
                    for (int c = 0; c < 3; ++c) row[c] += p[c];
                }
                for (int c = 0; c < 3; ++c) mean[c] += row[c]/3.0;
            }
            for (int c = 0; c < 3; ++c) pixels[key*TileBytes+j*3+c] = int(mean[c]/3.);
        }
    }
    return pixels;
}

inline void render(Spec s, const World& g, const Atlas& atlas, bool firstPerson,
                   unsigned char* rgb, bool highlight = true) {
    ushort view[49];
    egocentric(s,g,view);
    int w = firstPerson ? 7 : s.w, h = firstPerson ? 7 : s.h;
    for (int i = 0; i < w*h; ++i) {
        auto k = firstPerson ? viewPicture(view,i) : worldPicture(s,g,view,i,highlight);
        for (int v = 0; v < Pixels; ++v) {
            int y = i/w*Pixels+v, x = i%w*Pixels;
            std::copy_n(atlas.data()+k*TileBytes+v*Pixels*3,Pixels*3,rgb+(y*w*Pixels+x)*3);
        }
    }
}
#endif
} // namespace mg
