// Drive's transition and decision task, compiled as portable C++ for checks.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include "../../shaders/common.h"

namespace drive {
namespace host {
using std::min; using std::max; using std::clamp;
using std::sin; using std::cos; using std::tan; using std::atan; using std::atan2; using std::sqrt; using std::fabs; using std::floor;
#include "../../shaders/drive.h"
#include "../../shaders/drive_plan.h"
#include "../../shaders/drive_rollout.h"
#include "../../shaders/drive_curriculum.h"
}  // namespace host
using host::DriveWorld; using host::DriveAction; using host::DriveConfig; using host::DriveResult; using host::DriveTrace;
using host::DriveActor; using host::DriveAdvance;
#include "reference.h"
}  // namespace drive
