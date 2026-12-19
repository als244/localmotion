/*
 * Print the size of every struct the Python ctypes mirrors describe, and
 * the value of every constant they copy.
 *
 * A mirror that drifts from its C struct is not a compile error and not a
 * failed call: it is silent heap corruption, because ctypes writes the size it
 * believes in. Comparing the two sizes is the only cheap way to catch it.
 */

#include <stdio.h>
#include <stdlib.h>

#include <localmotion/pytorch_adapter.h>
#include <localmotion/pressurefit/pressurefit.h>
#include <localmotion/runtime.h>
#include <localmotion/simulator.h>

#define REPORT(name) printf("%s %zu\n", #name, sizeof(name))
#define REPORT_VALUE(name) \
    printf("%s %llu\n", #name, (unsigned long long)(name))

int main(void) {
    REPORT(LocalMotionPressureFitOptions);
    REPORT(LocalMotionPytorchPoolConfig);
    REPORT(LocalMotionPytorchRouteConfig);
    REPORT(LocalMotionPytorchAdapterConfig);
    REPORT(LocalMotionPytorchAdapterStatistics);
    REPORT(LocalMotionPytorchAdapterFailure);
    REPORT(LocalMotionMemoryPoolStatistics);
    REPORT(LocalMotionRuntimeStatistics);
    REPORT(LocalMotionAllocationEvent);
    REPORT(LocalMotionTraceConfig);
    REPORT(LocalMotionCopyOverlap);
    REPORT(LocalMotionSimulationDevice);
    REPORT(LocalMotionSimulationProgram);
    REPORT(LocalMotionSimulationResult);
    REPORT(LocalMotionScheduleAdmissionResult);
    REPORT(LocalMotionTransferRouteKey);
    REPORT(LocalMotionTransferCalibrationConfig);
    REPORT(LocalMotionTransferProfile);
    REPORT(LocalMotionTraceEvent);
    REPORT(LocalMotionTraceSummary);
    REPORT(LocalMotionAllocation);
    REPORT(LocalMotionRuntimeFailure);
    REPORT(LocalMotionPlanSlice);
    REPORT(LocalMotionObjectBinding);
    REPORT(LocalMotionObjectDescription);
    REPORT(LocalMotionObjectUpdate);
    REPORT(LocalMotionRuntimeAction);
    REPORT(LocalMotionTaskPublicationDescription);
    REPORT(LocalMotionTaskAllocationContractStep);
    REPORT(LocalMotionTaskDescription);
    REPORT(LocalMotionFixedPlacementDescription);
    REPORT(LocalMotionFixedDependencyDescription);
    REPORT(LocalMotionFixedLayoutDescription);
    REPORT(LocalMotionObjectSnapshot);
    REPORT(LocalMotionObjectLocationSnapshot);
    REPORT(LocalMotionPytorchAdapterCapabilities);
    REPORT(LocalMotionPytorchPhysicalAdmission);
    REPORT_VALUE(LOCALMOTION_PYTORCH_MEASUREMENT_SCOPE_BASE);
    return EXIT_SUCCESS;
}
