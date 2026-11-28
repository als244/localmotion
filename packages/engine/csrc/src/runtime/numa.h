/* Startup-only host placement. No accelerator or framework dependencies. */
#ifndef LOCALMOTION_NUMA_H
#define LOCALMOTION_NUMA_H
#include <localmotion/backend.h>

/* Returns the preferred host node, or -1 when disabled/unavailable. */
int localmotion_numa_initialize(const LocalMotionBackend *backend, int disabled);
void localmotion_numa_place(void *address, uint64_t bytes, int node);
void localmotion_numa_verify(void *address, uint64_t bytes, int node);
#endif
