// Rendering stub, so PufferLib's admiral.cu compiles verbatim without raylib for the host-emulated reference.
// The reference never renders: every function aborts if called, so the stub cannot stand in for real behavior.
// Only the names admiral.cu (with admiral.h, pufferenv.h and ini.h) uses are declared; values follow raylib.
//
// PI is the one name the simulation itself takes from raylib: gpu_spawn heads team 1's ships at PI
// (admiral.cu:174). raylib defines it as below; any literal of pi with 9 or more digits rounds to the same
// float, 0x40490FDB.
#pragma once

#include <stdio.h>
#include <stdlib.h>

#ifndef PI
#define PI 3.14159265358979323846f
#endif

typedef struct Color {
    unsigned char r, g, b, a;
} Color;
typedef struct Vector2 {
    float x, y;
} Vector2;
typedef struct Rectangle {
    float x, y, width, height;
} Rectangle;

#ifdef __cplusplus
#define ADM_STUB_COLOR(r, g, b, a) Color{r, g, b, a}
#else
#define ADM_STUB_COLOR(r, g, b, a) (Color){r, g, b, a}
#endif
#define RED ADM_STUB_COLOR(230, 41, 55, 255)
#define GREEN ADM_STUB_COLOR(0, 228, 48, 255)
#define YELLOW ADM_STUB_COLOR(253, 249, 0, 255)
#define SKYBLUE ADM_STUB_COLOR(102, 191, 255, 255)
#define GRAY ADM_STUB_COLOR(130, 130, 130, 255)
#define WHITE ADM_STUB_COLOR(255, 255, 255, 255)
#define RAYWHITE ADM_STUB_COLOR(245, 245, 245, 255)

static inline void adm_stub_called(const char* fn) {
    fprintf(stderr, "raylib stub called (%s): the Admiral reference must never render\n", fn);
    abort();
}

static inline void InitWindow(int w, int h, const char* t) {
    (void)w; (void)h; (void)t;
    adm_stub_called("InitWindow");
}
static inline void SetTargetFPS(int fps) { (void)fps; adm_stub_called("SetTargetFPS"); }
static inline void CloseWindow(void) { adm_stub_called("CloseWindow"); }
static inline void BeginDrawing(void) { adm_stub_called("BeginDrawing"); }
static inline void EndDrawing(void) { adm_stub_called("EndDrawing"); }
static inline void ClearBackground(Color c) { (void)c; adm_stub_called("ClearBackground"); }
static inline int GetScreenWidth(void) {
    adm_stub_called("GetScreenWidth");
    return 0;
}
static inline Color Fade(Color c, float alpha) {
    (void)alpha;
    adm_stub_called("Fade");
    return c;
}
static inline void DrawLineEx(Vector2 a, Vector2 b, float thick, Color c) {
    (void)a; (void)b; (void)thick; (void)c;
    adm_stub_called("DrawLineEx");
}
static inline void DrawCircleV(Vector2 center, float radius, Color c) {
    (void)center; (void)radius; (void)c;
    adm_stub_called("DrawCircleV");
}
static inline void DrawRectanglePro(Rectangle r, Vector2 origin, float rotation, Color c) {
    (void)r; (void)origin; (void)rotation; (void)c;
    adm_stub_called("DrawRectanglePro");
}
static inline void DrawRectangleRec(Rectangle r, Color c) {
    (void)r; (void)c;
    adm_stub_called("DrawRectangleRec");
}
static inline void DrawRectangle(int x, int y, int w, int h, Color c) {
    (void)x; (void)y; (void)w; (void)h; (void)c;
    adm_stub_called("DrawRectangle");
}
static inline void DrawTriangle(Vector2 a, Vector2 b, Vector2 c, Color color) {
    (void)a; (void)b; (void)c; (void)color;
    adm_stub_called("DrawTriangle");
}
static inline void DrawText(const char* s, int x, int y, int size, Color c) {
    (void)s; (void)x; (void)y; (void)size; (void)c;
    adm_stub_called("DrawText");
}
static inline int MeasureText(const char* s, int size) {
    (void)s; (void)size;
    adm_stub_called("MeasureText");
    return 0;
}
static inline const char* TextFormat(const char* fmt, ...) {
    (void)fmt;
    adm_stub_called("TextFormat");
    return "";
}
