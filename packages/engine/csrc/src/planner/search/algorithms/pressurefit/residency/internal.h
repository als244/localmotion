#ifndef LOCALMOTION_RESIDENCY_INTERNAL_H
#define LOCALMOTION_RESIDENCY_INTERNAL_H

/*
 * Reducing what a step holds resident, one cut at a time.
 *
 * A cut takes an alias out of residency over a range of boundaries. The
 * files here are the steps of choosing one: lists hold the residency as
 * spans per alias, spans price what residency costs where, cuts propose and
 * score the candidates, the index keeps them ordered over the boundaries
 * they relieve, the tree and the heap find the boundary in most excess, and
 * reduce drives the loop until the budget is met or nothing is left to cut.
 */

#include "../../../../internal.h"
#include "../residency_internal.h"

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct ResidencyCut {
    uint32_t alias;
    int32_t start;
    int32_t end;
} ResidencyCut;

typedef struct CutScore {
    uint64_t exposed_ns;
    int64_t values[4];
    uint64_t evict_exposed_ns;
    uint64_t fetch_exposed_ns;
    /* Exact signed Se + Sf - wTe - Tf: high * 2^64 + low. The sum of
       two uint64 windows and two durations needs more than 64 bits. */
    int64_t slack_high;
    uint64_t slack_low;
} CutScore;

typedef struct CutTiming {
    uint64_t prior_use_end_ns;
    uint64_t next_use_begin_ns;
    uint64_t evict_ns;
    uint64_t fetch_ns;
} CutTiming;

typedef struct IndexedCut {
    ResidencyCut cut;
    CutScore score;
    CutTiming timing;
    uint32_t first_boundary;
    uint32_t last_boundary;
} IndexedCut;

/* Every legal cut of the seed, and where each one helps.
 *
 * A cut relieves every boundary in [first_boundary, last_boundary]. The
 * cuts relieving a boundary are kept in stable tie-break order. They are
 * kept once per node of a segment
 * tree over the boundaries rather than once per boundary: a cut is recorded
 * on the O(log n) nodes that exactly cover its range, and the cuts that
 * relieve a boundary are the ones on the nodes from its leaf to the root.
 * A cut over a run as long as the step is recorded a few dozen times rather
 * than tens of thousands. Each device has its own tree; node `node` of
 * device `device` is slot `device * node_count + node`, nodes numbered from
 * 1 with the leaves from `leaf_base`, and its cuts in the order of strategy
 * mode `mode` are `refs[mode][node_offsets[slot] .. node_offsets[slot + 1])`. */
typedef struct CutIndex {
    IndexedCut *cuts;
    uint32_t cut_count;
    uint32_t cut_capacity;
    uint32_t *alias_offsets;
    uint32_t leaf_base;
    uint32_t node_count;
    uint64_t *node_offsets;
    uint32_t *refs[2];
    uint64_t ref_count;
} CutIndex;

void localmotion_residency_reset_residency_result(LocalMotionPressureFitResidencyResult *result);

int localmotion_residency_seed_residency(
    const LocalMotionPressureFitResidencyOptions *options,
    LocalMotionPressureFitResidencyResult *result
);

int localmotion_residency_reset_cut_candidates(LocalMotionPressureFitResidencyWorkspace *workspace);

void localmotion_residency_span_charge(
    const LocalMotionPressureFitResidencyProblem *problem,
    const LocalMotionPressureFitResidencyOptions *options,
    uint32_t alias,
    uint32_t start,
    uint32_t end,
    int32_t *charged_start,
    int32_t *charged_end
);

/* The span of `alias` holding cell `inside`, which must be resident. */
void localmotion_residency_span_around(
    const LocalMotionResidency *residency,
    uint32_t alias,
    uint32_t inside,
    uint32_t *start,
    uint32_t *end
);

int localmotion_residency_compare_score(
    const CutScore *left,
    const CutScore *right,
    int minimize_transfer
);

CutScore localmotion_residency_score_cut(
    const LocalMotionPressureFitResidencyProblem *problem,
    const ResidencyCut *cut
);

CutTiming localmotion_residency_cut_timing(
    const LocalMotionPressureFitResidencyProblem *problem, const ResidencyCut *cut
);

/* Boundary is a position: task boundary is about to start. At the terminal
 * position both task clocks equal the end of the compute timeline. */
CutScore localmotion_residency_score_at(
    const LocalMotionPressureFitResidencyProblem *problem,
    const IndexedCut *cut, uint32_t boundary, int minimize_transfer
);

int localmotion_residency_candidate_cut(
    const LocalMotionPressureFitResidencyProblem *problem,
    const LocalMotionResidency *residency,
    const uint32_t *first_required,
    const uint32_t *run_offsets,
    const int32_t *run_bounds,
    uint32_t alias,
    int32_t boundary,
    ResidencyCut *cut
);

int localmotion_residency_same_cut(const ResidencyCut *left, const ResidencyCut *right);

int localmotion_residency_select_cut(
    const LocalMotionPressureFitResidencyProblem *problem,
    uint32_t device,
    int32_t boundary,
    int minimize_transfer,
    const CutIndex *index,
    const uint8_t *active,
    uint32_t *cursors,
    ResidencyCut *selected,
    uint32_t *selected_id
);

void localmotion_residency_refresh_alias_candidates(
    const LocalMotionPressureFitResidencyProblem *problem,
    const LocalMotionResidency *residency,
    const uint32_t *first_required,
    const uint32_t *run_offsets,
    const int32_t *run_bounds,
    const CutIndex *index,
    uint8_t *active,
    uint32_t alias
);

/* Take the cut out of the residency: the cells it names, or, for a cut
 * that names none, a split after its boundary. */
int localmotion_residency_apply_cut(
    LocalMotionResidency *residency,
    const ResidencyCut *cut
);

void localmotion_residency_destroy_cut_index(CutIndex *index);

int localmotion_residency_prepare_seed_geometry(
    const LocalMotionPressureFitResidencyProblem *problem,
    const LocalMotionPressureFitResidencyOptions *options,
    LocalMotionPressureFitResidencyWorkspace *workspace
);

int localmotion_residency_prepare_base_pressure(
    const LocalMotionPressureFitResidencyProblem *problem,
    const LocalMotionPressureFitResidencyOptions *options,
    LocalMotionPressureFitResidencyWorkspace *workspace
);

int localmotion_residency_valid_problem(
    const LocalMotionPressureFitResidencyProblem *problem,
    const LocalMotionPressureFitResidencyOptions *options,
    const LocalMotionPressureFitResidencyResult *result
);

uint64_t localmotion_residency_tree_pressure_at(
    LocalMotionPressureFitResidencyWorkspace *workspace, uint32_t device, uint32_t boundary
);

void localmotion_residency_pressure_add(
    LocalMotionPressureFitResidencyWorkspace *workspace,
    uint32_t device,
    uint32_t first,
    uint32_t last,
    uint64_t delta
);

void localmotion_residency_reset_working_pressure(
    const LocalMotionPressureFitResidencyProblem *problem,
    const LocalMotionPressureFitResidencyOptions *options,
    LocalMotionPressureFitResidencyWorkspace *workspace
);

/*
 * One lazily validated max-excess candidate. Entries are ordered by the
 * exact selection total order of the reducer: larger excess first, then
 * smaller boundary, then smaller device priority, then smaller device
 * index. Stale entries -- those whose recorded excess does not match the
 * current pressure -- are corrected or discarded at pop time, so the heap
 * yields the same selection sequence as a full scan.
 */
typedef struct {
    uint64_t excess;
    uint32_t boundary;
    uint32_t priority;
    uint32_t device;
} ExcessEntry;

struct LocalMotionPressureFitResidencyWorkspace {
    uint32_t alias_count;
    uint32_t boundary_count;
    uint32_t device_count;
    uint64_t *pressure;
    uint32_t *first_required;
    /* Removable runs of the residency the geometry was built from, per
     * alias: run_offsets[alias] .. run_offsets[alias + 1] index run_bounds,
     * each run a (start, end) boundary pair, ascending within an alias. */
    uint32_t *run_offsets;
    int32_t *run_bounds;
    uint64_t run_count;
    uint64_t run_capacity;
    /* The seed the geometry was built from: the options' own. */
    const LocalMotionResidency *seed;
    uint64_t *base_pressure[2];
    /* Per cut-index node, how far its list has been scanned this reduction:
       everything before the cursor is a cut that has gone inactive. */
    uint32_t *node_cursors;
    uint32_t node_cursor_count;
    uint8_t *cut_active;
    uint32_t cut_active_capacity;
    ExcessEntry *excess_entries;
    uint64_t excess_count;
    uint64_t excess_capacity;
    CutIndex cut_index;
    const LocalMotionPressureFitResidencyProblem *geometry_problem;
    uint8_t pressure_valid[2];
};

int localmotion_residency_excess_heap_push(
    LocalMotionPressureFitResidencyWorkspace *workspace,
    ExcessEntry entry
);

int localmotion_residency_seed_excess_heap(
    const LocalMotionPressureFitResidencyProblem *problem,
    const LocalMotionPressureFitResidencyOptions *options,
    LocalMotionPressureFitResidencyWorkspace *workspace
);

int localmotion_residency_pop_worst_boundary(
    const LocalMotionPressureFitResidencyProblem *problem,
    const LocalMotionPressureFitResidencyOptions *options,
    LocalMotionPressureFitResidencyWorkspace *workspace,
    uint32_t *device,
    uint32_t *boundary,
    uint64_t *used_bytes
);

#endif  /* LOCALMOTION_RESIDENCY_INTERNAL_H */
