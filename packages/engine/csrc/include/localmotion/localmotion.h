#ifndef LOCALMOTION_H
#define LOCALMOTION_H

#include <stdint.h>

/*
 * Windows needs the declaration to differ between building the DLL and using
 * it, so the build defines LOCALMOTION_BUILDING and nothing else has to know.
 * Elsewhere one attribute covers both.
 */
#if defined(_WIN32)
#if defined(LOCALMOTION_BUILDING)
#define LOCALMOTION_API __declspec(dllexport)
#else
#define LOCALMOTION_API __declspec(dllimport)
#endif
#else
#define LOCALMOTION_API __attribute__((visibility("default")))
#endif

#include <localmotion/status.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * One ABI version for everything shipped in liblocalmotion.
 *
 * The simulator, the planner, the runtime, the admission replay and the
 * descriptor structs they exchange are built and shipped together, so they
 * cannot skew apart and one number covers them all. A caller that mirrors a
 * struct checks this, not a per-component version.
 *
 * Backends and the framework adapter keep their own versions: those are
 * compiled separately against a contract, and can genuinely differ from the
 * library they load into.
 */
#define LOCALMOTION_ABI_VERSION 1U

/* The one version every stored artifact carries; mirrored by
 * localmotion.schema.ARTIFACT_VERSION and folded into the schedule digest. */
#define LOCALMOTION_ARTIFACT_VERSION 1U

/* The version the loaded library was built with. */
LOCALMOTION_API uint32_t localmotion_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif
