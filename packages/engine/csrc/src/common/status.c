#include <localmotion/localmotion.h>

const char *localmotion_status_string(LocalMotionStatus status) {
    switch (status) {
        case LOCALMOTION_STATUS_OK:
            return "ok";
        case LOCALMOTION_STATUS_INVALID_ARGUMENT:
            return "invalid argument";
        case LOCALMOTION_STATUS_INTERNAL_FAILURE:
            return "internal failure";

        case LOCALMOTION_STATUS_NO_FEASIBLE_CANDIDATE:
            return "no feasible candidate";
        case LOCALMOTION_STATUS_PLANNER_INTERNAL_ERROR:
            return "planner internal error";
        case LOCALMOTION_STATUS_ANALYTIC_INFEASIBLE:
            return "analytically infeasible";

        case LOCALMOTION_STATUS_INITIAL_DEVICE_CAPACITY:
            return "initial residency exceeds device capacity";
        case LOCALMOTION_STATUS_INITIAL_SPILL_CAPACITY:
            return "initial residency exceeds spill capacity";
        case LOCALMOTION_STATUS_TASK_INPUT_DEADLOCK:
            return "task input deadlock";
        case LOCALMOTION_STATUS_TASK_DEVICE_CAPACITY:
            return "task exceeds device capacity";
        case LOCALMOTION_STATUS_FETCH_DEVICE_CAPACITY:
            return "fetch exceeds device capacity";
        case LOCALMOTION_STATUS_EVICT_SPILL_CAPACITY:
            return "evict exceeds spill capacity";
        case LOCALMOTION_STATUS_TRANSFER_DEADLOCK:
            return "transfer deadlock";
        case LOCALMOTION_STATUS_INVALID_RELEASE:
            return "invalid release";
        case LOCALMOTION_STATUS_RELEASE_TRANSFER_CONFLICT:
            return "release conflicts with a transfer";
        case LOCALMOTION_STATUS_INVALID_EVICT:
            return "invalid evict";
        case LOCALMOTION_STATUS_INVALID_FETCH:
            return "invalid fetch";
        case LOCALMOTION_STATUS_FINAL_RESIDENCY:
            return "final residency unsatisfied";
        case LOCALMOTION_STATUS_SIMULATION_INTERNAL_ERROR:
            return "simulator internal error";
        case LOCALMOTION_STATUS_INVALID_WRITE_BACK:
            return "invalid write-back";

        case LOCALMOTION_STATUS_OUT_OF_MEMORY:
            return "out of memory";
        case LOCALMOTION_STATUS_NO_PROGRESS:
            return "out of memory with nothing left to release";
        case LOCALMOTION_STATUS_INVALID_STATE:
            return "invalid state";
        case LOCALMOTION_STATUS_PLAN_VIOLATION:
            return "execution plan violation";
        case LOCALMOTION_STATUS_BACKEND_FAILURE:
            return "backend failure";
        case LOCALMOTION_STATUS_WORKER_FAILURE:
            return "worker thread failure";
        case LOCALMOTION_STATUS_CLOSED:
            return "runtime is closed";
        case LOCALMOTION_STATUS_TASK_ALLOCATION_ENVELOPE_EXCEEDED:
            return "task allocation envelope exceeded";
        case LOCALMOTION_STATUS_TASK_ALLOCATION_CONTRACT_MISMATCH:
            return "task allocation contract mismatch";
        case LOCALMOTION_STATUS_UNSUPPORTED:
            return "not provided by this implementation";

        case LOCALMOTION_STATUS_REPLAY_INFEASIBLE:
            return "replay is infeasible";
        case LOCALMOTION_STATUS_INVALID_OPERATIONS:
            return "invalid operation sequence";
    }
    return "unknown status";
}

uint32_t localmotion_abi_version(void) {
    return LOCALMOTION_ABI_VERSION;
}
