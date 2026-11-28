/* Which lock covers what, and who may take it. */
#include "internal.h"

void localmotion_memory_pool_lock_foreground(LocalMotionMemoryPool *pool) {
    (void)atomic_fetch_add_explicit(
        &pool->foreground_waiters, 1U, memory_order_relaxed
    );
    while (atomic_load_explicit(
               &pool->reservation_waiters, memory_order_acquire
           ) != 0U || pthread_mutex_trylock(&pool->lock) != 0) {
        localmotion_pool_cpu_relax();
    }
    (void)atomic_fetch_sub_explicit(
        &pool->foreground_waiters, 1U, memory_order_relaxed
    );
}

void localmotion_memory_pool_unlock_foreground(LocalMotionMemoryPool *pool) {
    pthread_mutex_unlock(&pool->lock);
}

void localmotion_memory_pool_declare_reservation(LocalMotionMemoryPool *pool) {
    (void)atomic_fetch_add_explicit(
        &pool->reservation_waiters, 1U, memory_order_release
    );
}

void localmotion_memory_pool_relinquish_reservation(
    LocalMotionMemoryPool *pool
) {
    (void)atomic_fetch_sub_explicit(
        &pool->reservation_waiters, 1U, memory_order_release
    );
}

void localmotion_memory_pool_lock_reservation(LocalMotionMemoryPool *pool) {
    localmotion_memory_pool_declare_reservation(pool);
    while (pthread_mutex_trylock(&pool->lock) != 0) {
        localmotion_pool_cpu_relax();
    }
}

int localmotion_memory_pool_try_lock_reservation(LocalMotionMemoryPool *pool) {
    return pthread_mutex_trylock(&pool->lock) == 0;
}

void localmotion_memory_pool_unlock_reservation(LocalMotionMemoryPool *pool) {
    pthread_mutex_unlock(&pool->lock);
}

int localmotion_memory_pool_try_lock_reclamation(LocalMotionMemoryPool *pool) {
    const int reservation_waiting = atomic_load_explicit(
        &pool->reservation_waiters, memory_order_acquire
    ) != 0U;
    /*
     * A destination reservation may depend on a completed retirement from
     * the same causal prefix. Let that reclamation satisfy the reservation
     * before either yields to foreground allocation. Without this ordering,
     * each worker operation can wait for the other indefinitely.
     */
    if ((!reservation_waiting && atomic_load_explicit(
             &pool->foreground_waiters, memory_order_relaxed
         ) != 0U) || pthread_mutex_trylock(&pool->lock) != 0) {
        return 0;
    }
    if (!reservation_waiting && atomic_load_explicit(
            &pool->foreground_waiters, memory_order_relaxed
        ) != 0U) {
        pthread_mutex_unlock(&pool->lock);
        return 0;
    }
    return 1;
}

void localmotion_memory_pool_unlock_reclamation(LocalMotionMemoryPool *pool) {
    pthread_mutex_unlock(&pool->lock);
}
