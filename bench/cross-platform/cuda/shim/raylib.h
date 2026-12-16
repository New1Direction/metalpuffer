// Rendering stub, so PufferLib's breakout.cu compiles verbatim without raylib for the CUDA parity harness.
// The harness never renders: every function aborts if called, so the stub cannot stand in for real behavior.
// Only the names breakout.cu, pufferenv.h and ini.h use are declared. Colors use raylib's values.
#pragma once

#include <stdio.h>
#include <stdlib.h>

typedef struct Color {
    unsigned char r, g, b, a;
} Color;
typedef struct Texture2D {
    unsigned int id;
    int width, height, mipmaps, format;
} Texture2D;
typedef struct Rectangle {
    float x, y, width, height;
} Rectangle;
typedef struct Vector2 {
    float x, y;
} Vector2;

#ifdef __cplusplus
#define PUF_STUB_COLOR(r, g, b, a) Color{r, g, b, a}
#else
#define PUF_STUB_COLOR(r, g, b, a) (Color){r, g, b, a}
#endif
#define RED PUF_STUB_COLOR(230, 41, 55, 255)
#define ORANGE PUF_STUB_COLOR(255, 161, 0, 255)
#define YELLOW PUF_STUB_COLOR(253, 249, 0, 255)
#define GREEN PUF_STUB_COLOR(0, 228, 48, 255)
#define SKYBLUE PUF_STUB_COLOR(102, 191, 255, 255)
#define BLUE PUF_STUB_COLOR(0, 121, 241, 255)
#define WHITE PUF_STUB_COLOR(255, 255, 255, 255)

enum { KEY_TAB = 258, KEY_ESCAPE = 256 };

static inline void puf_stub_called(const char* fn) {
    fprintf(stderr, "raylib stub called (%s): the parity harness must never render\n", fn);
    abort();
}
static inline void InitWindow(int w, int h, const char* t) { (void)w; (void)h; (void)t; puf_stub_called("InitWindow"); }
static inline void SetTargetFPS(int fps) { (void)fps; puf_stub_called("SetTargetFPS"); }
static inline Texture2D LoadTexture(const char* p) {
    (void)p;
    puf_stub_called("LoadTexture");
    Texture2D t = {0, 0, 0, 0, 0};
    return t;
}
static inline void UnloadTexture(Texture2D t) { (void)t; puf_stub_called("UnloadTexture"); }
static inline void CloseWindow(void) { puf_stub_called("CloseWindow"); }
static inline int IsKeyDown(int k) { (void)k; puf_stub_called("IsKeyDown"); return 0; }
static inline int IsKeyPressed(int k) { (void)k; puf_stub_called("IsKeyPressed"); return 0; }
static inline void ToggleFullscreen(void) { puf_stub_called("ToggleFullscreen"); }
static inline void BeginDrawing(void) { puf_stub_called("BeginDrawing"); }
static inline void EndDrawing(void) { puf_stub_called("EndDrawing"); }
static inline void ClearBackground(Color c) { (void)c; puf_stub_called("ClearBackground"); }
static inline void DrawRectangle(int x, int y, int w, int h, Color c) {
    (void)x; (void)y; (void)w; (void)h; (void)c;
    puf_stub_called("DrawRectangle");
}
static inline void DrawTexturePro(Texture2D t, Rectangle s, Rectangle d, Vector2 o, float r, Color c) {
    (void)t; (void)s; (void)d; (void)o; (void)r; (void)c;
    puf_stub_called("DrawTexturePro");
}
static inline void DrawText(const char* s, int x, int y, int size, Color c) {
    (void)s; (void)x; (void)y; (void)size; (void)c;
    puf_stub_called("DrawText");
}
static inline const char* TextFormat(const char* fmt, ...) {
    (void)fmt;
    puf_stub_called("TextFormat");
    return "";
}
