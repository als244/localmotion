#include "internal.h"

#include <stdint.h>
#include <stdlib.h>

static int align_up(uint64_t value, uint64_t alignment, uint64_t *result) {
    uint64_t remainder = value % alignment;
    uint64_t addition = remainder == 0U ? 0U : alignment - remainder;
    if (addition > UINT64_MAX - value) {
        return -1;
    }
    *result = value + addition;
    return 0;
}

static uint64_t align_down(uint64_t value, uint64_t alignment) {
    return value - value % alignment;
}

static LocalMotionRange *acquire_node(LocalMotionRangeAllocator *allocator) {
    LocalMotionRange *node = allocator->available_nodes;
    if (node != NULL) {
        allocator->available_nodes = node->next;
        *node = (LocalMotionRange){0};
        return node;
    }
    if (allocator->node_storage != NULL) {
        return NULL;
    }
    node = calloc(1U, sizeof(*node));
    if (node != NULL) {
        ++allocator->node_capacity;
    }
    return node;
}

static void release_node(
    LocalMotionRangeAllocator *allocator,
    LocalMotionRange *node
) {
    if (node == NULL) {
        return;
    }
    *node = (LocalMotionRange){.next = allocator->available_nodes};
    allocator->available_nodes = node;
}

static void initialize_node_arena(
    LocalMotionRangeAllocator *allocator,
    LocalMotionRange *nodes,
    uint64_t node_capacity
) {
    allocator->node_storage = nodes;
    allocator->node_capacity = node_capacity;
    allocator->available_nodes = NULL;
    for (uint64_t index = node_capacity; index > 0U; --index) {
        LocalMotionRange *node = &nodes[index - 1U];
        *node = (LocalMotionRange){.next = allocator->available_nodes};
        allocator->available_nodes = node;
    }
}

static int allocate_from_range(
    LocalMotionRangeAllocator *allocator,
    LocalMotionRange *selected,
    LocalMotionRange *previous,
    uint64_t aligned,
    uint64_t bytes,
    uint64_t *offset
) {
    uint64_t leading = aligned - selected->offset;
    uint64_t trailing = selected->bytes - leading - bytes;
    if (leading != 0U && trailing != 0U) {
        LocalMotionRange *tail = acquire_node(allocator);
        if (tail == NULL) {
            return -1;
        }
        tail->offset = aligned + bytes;
        tail->bytes = trailing;
        tail->next = selected->next;
        selected->bytes = leading;
        selected->next = tail;
    } else if (leading != 0U) {
        selected->bytes = leading;
    } else if (trailing != 0U) {
        selected->offset = aligned + bytes;
        selected->bytes = trailing;
    } else if (previous == NULL) {
        allocator->free_ranges = selected->next;
        release_node(allocator, selected);
    } else {
        previous->next = selected->next;
        release_node(allocator, selected);
    }
    allocator->allocated += bytes;
    if (allocator->allocated > allocator->peak_allocated) {
        allocator->peak_allocated = allocator->allocated;
    }
    *offset = aligned;
    return 0;
}

int localmotion_range_initialize(
    LocalMotionRangeAllocator *allocator,
    uint64_t capacity
) {
    if (allocator == NULL) {
        return -1;
    }
    *allocator = (LocalMotionRangeAllocator){0};
    allocator->capacity = capacity;
    if (capacity == 0U) {
        return 0;
    }
    allocator->free_ranges = acquire_node(allocator);
    if (allocator->free_ranges == NULL) {
        return -1;
    }
    allocator->free_ranges->bytes = capacity;
    return 0;
}

int localmotion_range_initialize_with_nodes(
    LocalMotionRangeAllocator *allocator,
    uint64_t capacity,
    LocalMotionRange *nodes,
    uint64_t node_capacity
) {
    if (allocator == NULL || nodes == NULL || node_capacity == 0U) {
        return -1;
    }
    *allocator = (LocalMotionRangeAllocator){0};
    initialize_node_arena(allocator, nodes, node_capacity);
    allocator->capacity = capacity;
    if (capacity == 0U) {
        return 0;
    }
    allocator->free_ranges = acquire_node(allocator);
    if (allocator->free_ranges == NULL) {
        return -1;
    }
    allocator->free_ranges->bytes = capacity;
    return 0;
}

static int clone_extended_contents(
    const LocalMotionRangeAllocator *source,
    uint64_t capacity,
    LocalMotionRangeAllocator *destination
) {
    if (source == NULL || destination == NULL || capacity < source->capacity) {
        return -1;
    }
    destination->capacity = capacity;
    destination->allocated = source->allocated;
    destination->peak_allocated = source->peak_allocated;
    destination->free_ranges = NULL;
    LocalMotionRange **tail = &destination->free_ranges;
    for (const LocalMotionRange *range = source->free_ranges; range != NULL;
         range = range->next) {
        LocalMotionRange *copy = acquire_node(destination);
        if (copy == NULL) {
            localmotion_range_destroy(destination);
            return -1;
        }
        copy->offset = range->offset;
        copy->bytes = range->bytes;
        *tail = copy;
        tail = &copy->next;
    }
    if (capacity == source->capacity) {
        return 0;
    }
    uint64_t extension = capacity - source->capacity;
    LocalMotionRange *last = destination->free_ranges;
    if (last != NULL) {
        while (last->next != NULL) {
            last = last->next;
        }
    }
    if (last != NULL && last->offset + last->bytes == source->capacity) {
        last->bytes += extension;
        return 0;
    }
    LocalMotionRange *created = acquire_node(destination);
    if (created == NULL) {
        localmotion_range_destroy(destination);
        return -1;
    }
    created->offset = source->capacity;
    created->bytes = extension;
    if (last == NULL) {
        destination->free_ranges = created;
    } else {
        last->next = created;
    }
    return 0;
}

int localmotion_range_clone_extended_with_nodes(
    const LocalMotionRangeAllocator *source,
    uint64_t capacity,
    LocalMotionRangeAllocator *destination,
    LocalMotionRange *nodes,
    uint64_t node_capacity
) {
    if (destination == NULL || nodes == NULL || node_capacity == 0U) {
        return -1;
    }
    *destination = (LocalMotionRangeAllocator){0};
    initialize_node_arena(destination, nodes, node_capacity);
    return clone_extended_contents(source, capacity, destination);
}

void localmotion_range_destroy(LocalMotionRangeAllocator *allocator) {
    if (allocator == NULL) {
        return;
    }
    if (allocator->node_storage == NULL) {
        LocalMotionRange *range = allocator->free_ranges;
        while (range != NULL) {
            LocalMotionRange *next = range->next;
            free(range);
            range = next;
        }
        range = allocator->available_nodes;
        while (range != NULL) {
            LocalMotionRange *next = range->next;
            free(range);
            range = next;
        }
    }
    *allocator = (LocalMotionRangeAllocator){0};
}

int localmotion_range_allocate(
    LocalMotionRangeAllocator *allocator,
    uint64_t bytes,
    uint64_t alignment,
    uint64_t *offset
) {
    LocalMotionRange *previous = NULL;
    for (LocalMotionRange *range = allocator->free_ranges; range != NULL;
         range = range->next) {
        uint64_t aligned;
        if (align_up(range->offset, alignment, &aligned) != 0 ||
            aligned < range->offset || aligned - range->offset > range->bytes) {
            previous = range;
            continue;
        }
        uint64_t leading = aligned - range->offset;
        if (bytes > range->bytes - leading) {
            previous = range;
            continue;
        }
        return allocate_from_range(
            allocator, range, previous, aligned, bytes, offset
        );
    }
    return 1;
}

int localmotion_range_allocate_best_fit_low(
    LocalMotionRangeAllocator *allocator,
    uint64_t bytes,
    uint64_t alignment,
    uint64_t *offset
) {
    LocalMotionRange *selected = NULL;
    LocalMotionRange *selected_previous = NULL;
    uint64_t selected_aligned = 0U;
    uint64_t selected_bytes = UINT64_MAX;
    LocalMotionRange *previous = NULL;
    for (LocalMotionRange *range = allocator->free_ranges; range != NULL;
         range = range->next) {
        uint64_t aligned;
        if (align_up(range->offset, alignment, &aligned) != 0 ||
            aligned < range->offset || aligned - range->offset > range->bytes) {
            previous = range;
            continue;
        }
        const uint64_t leading = aligned - range->offset;
        if (bytes > range->bytes - leading) {
            previous = range;
            continue;
        }
        if (range->bytes < selected_bytes ||
            (range->bytes == selected_bytes && aligned < selected_aligned)) {
            selected = range;
            selected_previous = previous;
            selected_aligned = aligned;
            selected_bytes = range->bytes;
        }
        previous = range;
    }
    if (selected == NULL) {
        return 1;
    }
    return allocate_from_range(
        allocator,
        selected,
        selected_previous,
        selected_aligned,
        bytes,
        offset
    );
}

int localmotion_range_allocate_best_fit_high(
    LocalMotionRangeAllocator *allocator,
    uint64_t bytes,
    uint64_t alignment,
    uint64_t *offset
) {
    LocalMotionRange *selected = NULL;
    LocalMotionRange *selected_previous = NULL;
    uint64_t selected_aligned = 0U;
    uint64_t selected_bytes = UINT64_MAX;
    LocalMotionRange *previous = NULL;
    for (LocalMotionRange *range = allocator->free_ranges; range != NULL;
         range = range->next) {
        uint64_t end = range->offset + range->bytes;
        if (bytes > range->bytes || end < range->offset) {
            previous = range;
            continue;
        }
        uint64_t aligned = align_down(end - bytes, alignment);
        if (aligned < range->offset) {
            previous = range;
            continue;
        }
        if (range->bytes < selected_bytes ||
            (range->bytes == selected_bytes && aligned > selected_aligned)) {
            selected = range;
            selected_previous = previous;
            selected_aligned = aligned;
            selected_bytes = range->bytes;
        }
        previous = range;
    }
    if (selected == NULL) {
        return 1;
    }
    return allocate_from_range(
        allocator,
        selected,
        selected_previous,
        selected_aligned,
        bytes,
        offset
    );
}

int localmotion_range_allocate_highest(
    LocalMotionRangeAllocator *allocator,
    uint64_t bytes,
    uint64_t alignment,
    uint64_t minimum_offset,
    uint64_t *offset
) {
    LocalMotionRange *selected = NULL;
    LocalMotionRange *selected_previous = NULL;
    uint64_t selected_aligned = 0U;
    LocalMotionRange *previous = NULL;
    for (LocalMotionRange *range = allocator->free_ranges; range != NULL;
         range = range->next) {
        const uint64_t end = range->offset + range->bytes;
        const uint64_t start = range->offset > minimum_offset
            ? range->offset
            : minimum_offset;
        if (end < range->offset || start > end || bytes > end - start) {
            previous = range;
            continue;
        }
        const uint64_t aligned = align_down(end - bytes, alignment);
        if (aligned < start) {
            previous = range;
            continue;
        }
        if (selected == NULL || aligned > selected_aligned) {
            selected = range;
            selected_previous = previous;
            selected_aligned = aligned;
        }
        previous = range;
    }
    if (selected == NULL) {
        return 1;
    }
    return allocate_from_range(
        allocator,
        selected,
        selected_previous,
        selected_aligned,
        bytes,
        offset
    );
}

int localmotion_range_allocate_at(
    LocalMotionRangeAllocator *allocator,
    uint64_t offset,
    uint64_t bytes
) {
    if (allocator == NULL || bytes == 0U ||
        offset > allocator->capacity || bytes > allocator->capacity - offset) {
        return -1;
    }
    LocalMotionRange *previous = NULL;
    for (LocalMotionRange *range = allocator->free_ranges; range != NULL;
         range = range->next) {
        if (offset < range->offset) {
            return 1;
        }
        const uint64_t leading = offset - range->offset;
        if (leading <= range->bytes && bytes <= range->bytes - leading) {
            return allocate_from_range(
                allocator, range, previous, offset, bytes, &(uint64_t){0}
            );
        }
        previous = range;
    }
    return 1;
}

int localmotion_range_free(
    LocalMotionRangeAllocator *allocator,
    uint64_t offset,
    uint64_t bytes
) {
    if (bytes == 0U) {
        return 0;
    }
    LocalMotionRange *node = acquire_node(allocator);
    if (node == NULL) {
        return -1;
    }
    node->offset = offset;
    node->bytes = bytes;
    LocalMotionRange *previous = NULL;
    LocalMotionRange *current = allocator->free_ranges;
    while (current != NULL && current->offset < offset) {
        previous = current;
        current = current->next;
    }
    node->next = current;
    if (previous == NULL) {
        allocator->free_ranges = node;
    } else {
        previous->next = node;
    }
    if (node->next != NULL && node->offset + node->bytes == node->next->offset) {
        LocalMotionRange *next = node->next;
        node->bytes += next->bytes;
        node->next = next->next;
        release_node(allocator, next);
    }
    if (previous != NULL && previous->offset + previous->bytes == node->offset) {
        previous->bytes += node->bytes;
        previous->next = node->next;
        release_node(allocator, node);
    }
    allocator->allocated -= bytes;
    return 0;
}

uint64_t localmotion_range_free_bytes(
    const LocalMotionRangeAllocator *allocator
) {
    return allocator->capacity - allocator->allocated;
}

uint64_t localmotion_range_free_prefix(
    const LocalMotionRangeAllocator *allocator
) {
    const LocalMotionRange *first = allocator->free_ranges;
    return first != NULL && first->offset == 0U ? first->bytes : 0U;
}

uint64_t localmotion_range_largest_free(
    const LocalMotionRangeAllocator *allocator
) {
    uint64_t largest = 0U;
    for (const LocalMotionRange *range = allocator->free_ranges; range != NULL;
         range = range->next) {
        if (range->bytes > largest) {
            largest = range->bytes;
        }
    }
    return largest;
}
