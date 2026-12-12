/* Buffered positional reads for sparse file-backed parameters. These files
   can start at arbitrary byte offsets and are separate from the direct-I/O
   spill pool. Jobs share open descriptors and own disjoint cache slots. */
#include "internal.h"

#include <errno.h>
#include <limits.h>
#include <unistd.h>

/* Private binding for execution.file_cache. Return an errno value so a
   worker can propagate failures without publishing a partially filled slot. */
LOCALMOTION_SSD_API int localmotion_ssd_read_rows(
    int fd, uint64_t offset, uint64_t first_row, uint64_t rows,
    uint64_t width, uint64_t capacity, unsigned char *destination,
    uint64_t count, const int64_t *ids, const int64_t *slots) {
    if (fd < 0 || width == 0 || width > SSIZE_MAX || offset > INT64_MAX ||
        rows > (INT64_MAX - offset) / width || capacity > SIZE_MAX / width ||
        count > capacity || destination == NULL || ids == NULL || slots == NULL)
        return EINVAL;
    for (uint64_t i = 0; i < count; ++i) {
        if (ids[i] < 0 || (uint64_t)ids[i] < first_row ||
            (uint64_t)ids[i] - first_row >= rows ||
            slots[i] < 0 || (uint64_t)slots[i] >= capacity)
            return EINVAL;
        const uint64_t position = offset + ((uint64_t)ids[i] - first_row) * width;
        unsigned char *target = destination + (uint64_t)slots[i] * width;
        uint64_t done = 0;
        while (done < width) {
            const ssize_t n = pread(fd, target + done, width - done,
                                    (off_t)(position + done));
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) return errno;
            if (n == 0) return ENODATA;
            done += (uint64_t)n;
        }
    }
    return 0;
}
