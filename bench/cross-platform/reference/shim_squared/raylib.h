// CPU stand-in for the raylib calls squared.h makes, so the upstream header compiles unchanged without raylib.
// The reference never renders: IsWindowReady() is false, so puf_render and puf_close draw nothing, and no key is
// ever down. Key codes are raylib 5.5's.
#pragma once
#include <stdbool.h>

typedef struct Color {
    unsigned char r, g, b, a;
} Color;

enum {
    KEY_A = 65,
    KEY_D = 68,
    KEY_S = 83,
    KEY_W = 87,
    KEY_ESCAPE = 256,
    KEY_RIGHT = 262,
    KEY_LEFT = 263,
    KEY_DOWN = 264,
    KEY_UP = 265,
    KEY_LEFT_SHIFT = 340,
};

static inline bool IsWindowReady(void) {
    return false;
}

static inline bool IsKeyDown(int key) {
    (void)key;
    return false;
}

static inline void InitWindow(int width, int height, const char* title) {
    (void)width;
    (void)height;
    (void)title;
}

static inline void SetTargetFPS(int fps) {
    (void)fps;
}

static inline void BeginDrawing(void) {
}

static inline void EndDrawing(void) {
}

static inline void ClearBackground(Color color) {
    (void)color;
}

static inline void DrawRectangle(int x, int y, int width, int height, Color color) {
    (void)x;
    (void)y;
    (void)width;
    (void)height;
    (void)color;
}

static inline void CloseWindow(void) {
}
