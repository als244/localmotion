/* Structure sizes, so a caller mirroring these layouts checks its mirror
 * at load instead of discovering a mismatch as corrupted fields.
 *
 * This is the one planner file that includes a search's header: the sizes
 * it reports span the generic planner and whichever searches ship, and a
 * size check has to see the real definitions.
 */

#include <localmotion/planner.h>
#include <localmotion/pressurefit/pressurefit.h>

uint64_t localmotion_planner_struct_size(uint32_t which) {
    switch (which) {
    case LOCALMOTION_PRESSUREFIT_STRUCT_OPTIONS:
        return sizeof(LocalMotionPressureFitOptions);
    case LOCALMOTION_PRESSUREFIT_STRUCT_WORK_DIAGNOSTICS:
        return sizeof(LocalMotionPressureFitWorkDiagnostics);
    case LOCALMOTION_PRESSUREFIT_STRUCT_CANDIDATE_DIAGNOSTIC:
        return sizeof(LocalMotionPressureFitCandidateDiagnostic);
    case LOCALMOTION_PRESSUREFIT_STRUCT_SECTION_TIMING:
        return sizeof(LocalMotionPressureFitSectionTiming);
    case LOCALMOTION_PRESSUREFIT_STRUCT_REDUCTION_STEP:
        return sizeof(LocalMotionPressureFitReductionStep);
    case LOCALMOTION_STRUCT_ADMISSION_FACTS:
        return sizeof(LocalMotionAdmissionFacts);
    case LOCALMOTION_STRUCT_LAYOUT_REUSE_PROBLEM:
        return sizeof(LocalMotionLayoutReuseProblem);
    case LOCALMOTION_STRUCT_LAYOUT_REUSE_RESULT:
        return sizeof(LocalMotionLayoutReuseResult);
    case LOCALMOTION_PRESSUREFIT_STRUCT_BEST_PLACED_RECORD:
        return sizeof(LocalMotionPressureFitBestPlacedRecord);
    case LOCALMOTION_PRESSUREFIT_STRUCT_RESULT:
        return sizeof(LocalMotionPressureFitResult);
    default:
        return 0U;
    }
}
