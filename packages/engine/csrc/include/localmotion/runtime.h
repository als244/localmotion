/*
 * The neutral runtime's public API, in the order a program uses it.
 *
 * This header is the umbrella: it includes one header per subsystem, and
 * including it gives the whole API. The parts are vocabulary (statuses,
 * reasons, enumerations), lanes (what moves bytes between two pools), pool
 * memory (where a pool's memory comes from), library (what a separately
 * loaded library offers), descriptions (what a caller declares), diagnostics
 * (what the runtime reports), lifecycle (opening and closing a runtime and a
 * plan), pools, objects, plan admission, task boundaries, telemetry, and
 * timing (work timed against the runtime's own events). Each may also be
 * included on its own.
 */

#ifndef LOCALMOTION_RUNTIME_H
#define LOCALMOTION_RUNTIME_H

#include <localmotion/runtime/vocabulary.h>

#include <localmotion/runtime/lane.h>
#include <localmotion/runtime/pool_memory.h>
#include <localmotion/runtime/library.h>
#include <localmotion/runtime/descriptions.h>
#include <localmotion/runtime/diagnostics.h>

#include <localmotion/runtime/lifecycle.h>
#include <localmotion/runtime/pools.h>
#include <localmotion/runtime/objects.h>
#include <localmotion/runtime/plan.h>
#include <localmotion/runtime/tasks.h>
#include <localmotion/runtime/telemetry.h>
#include <localmotion/runtime/timing.h>

#endif
