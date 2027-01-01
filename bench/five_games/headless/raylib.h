// Types used by Ocean's headers. There is no renderer in this benchmark.
// Input sees no window. Abort if a rendering path is accidentally reached.
#pragma once
#include <stdlib.h>

#define PI 3.14159265358979323846f
typedef struct { float x, y; } Vector2;
typedef struct { float x, y, z; } Vector3;
typedef struct { float x, y, width, height; } Rectangle;
typedef struct { unsigned char r, g, b, a; } Color;
typedef struct { unsigned id; int width, height; } Texture2D;
typedef struct { Texture2D texture; } RenderTexture2D;
typedef struct { Vector3 position, target, up; float fovy; int projection; } Camera3D;
typedef struct { float m0,m4,m8,m12, m1,m5,m9,m13, m2,m6,m10,m14, m3,m7,m11,m15; } Matrix;
typedef struct { int vertexCount; float *vertices; } Mesh;
typedef struct { Color color; } MaterialMap;
typedef struct { MaterialMap *maps; } Material;
typedef struct { int meshCount; Mesh *meshes; int *meshMaterial; Material *materials; } Model;

#define BLACK ((Color){0})
#define BLUE ((Color){0})
#define GREEN ((Color){0})
#define LIME ((Color){0})
#define ORANGE ((Color){0})
#define PURPLE ((Color){0})
#define RED ((Color){0})
#define SKYBLUE ((Color){0})
#define WHITE ((Color){0})
#define MATERIAL_MAP_DIFFUSE 0
#define CAMERA_PERSPECTIVE 0
#define IsWindowReady() 0
#define IsKeyDown(...) 0
#define IsKeyPressed(...) 0
#define IsMouseButtonDown(...) 0
#define GetMouseWheelMove() 0.0f
#define GetMouseDelta() ((Vector2){0})

#define BeginBlendMode(...) abort()
#define BeginDrawing(...) abort()
#define BeginMode3D(...) abort()
#define BeginScissorMode(...) abort()
#define BeginTextureMode(...) abort()
#define ClearBackground(...) abort()
#define CloseWindow(...) abort()
#define ColorAlpha(...) (abort(), (Color){0})
#define DrawCircle(...) abort()
#define DrawCircleLines(...) abort()
#define DrawCube(...) abort()
#define DrawCubeWires(...) abort()
#define DrawCylinderEx(...) abort()
#define DrawCylinderWiresEx(...) abort()
#define DrawLine3D(...) abort()
#define DrawLineV(...) abort()
#define DrawMesh(...) abort()
#define DrawPixel(...) abort()
#define DrawRectangle(...) abort()
#define DrawRectangleLines(...) abort()
#define DrawSphere(...) abort()
#define DrawText(...) abort()
#define DrawTextEx(...) abort()
#define DrawTexturePro(...) abort()
#define DrawTextureRec(...) abort()
#define EnableCursor(...) abort()
#define EndBlendMode(...) abort()
#define EndDrawing(...) abort()
#define EndMode3D(...) abort()
#define EndScissorMode(...) abort()
#define EndTextureMode(...) abort()
#define FileExists(...) (abort(), 0)
#define GetFrameTime(...) (abort(), 0.0f)
#define InitWindow(...) abort()
#define LoadModel(...) (abort(), (Model){0})
#define LoadRenderTexture(...) (abort(), (RenderTexture2D){0})
#define LoadTexture(...) (abort(), (Texture2D){0})
#define MeasureText(...) (abort(), 0)
#define SetConfigFlags(...) abort()
#define SetTargetFPS(...) abort()
#define SetWindowFocused(...) abort()
#define TextFormat(...) (abort(), "")
#define TraceLog(...) abort()
#define UnloadModel(...) abort()
#define UnloadRenderTexture(...) abort()
#define UnloadTexture(...) abort()
