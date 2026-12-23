// An independent scalar implementation of the Drive rules, used only to check the GPU.
// Built twice from reference.c: _f32 in single precision and _f64 in double.
#pragma once
#include "../../shaders/common.h"
#ifndef __cplusplus
#define DRIVE_TYPES_ONLY
#include "../../shaders/drive.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    uint32_t event, steps, hit;
    double time, x, y, yaw, v, min_clear, impact, effort, score;
    double margin;  // how close any yes-or-no driving decision came to a tie, in metres
} RefResult;
typedef struct { double x, y, yaw, v; } RefTrace;

// Runs one branch. path, if given, receives steps + 1 samples of the body centre.
void drive_ref_f32(const DriveWorld* root, DriveAction act, DriveConfig cfg, uint32_t horizon, RefResult* out, RefTrace* path);
void drive_ref_f64(const DriveWorld* root, DriveAction act, DriveConfig cfg, uint32_t horizon, RefResult* out, RefTrace* path);
#ifdef __cplusplus
}
#endif
