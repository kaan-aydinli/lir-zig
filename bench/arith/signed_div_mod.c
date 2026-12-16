#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

static int64_t now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (int64_t)ts.tv_sec * INT64_C(1000000000) + ts.tv_nsec;
}

static int64_t kernel(int64_t limit) {
    int64_t acc = 0;
    for (int64_t i = -limit; i < limit; ++i) {
        const int64_t value = i * 31 - 12345;
        acc = acc + value / -7;
        acc = acc - value % -7;
    }
    return acc;
}

int main(void) {
    const int64_t limit = 4000000;
    int64_t elapsed = 0;
    int64_t checksum = 0;
    for (int64_t rep = 0; rep < 3; ++rep) {
        const int64_t t0 = now_ns();
        checksum = kernel(limit);
        const int64_t t1 = now_ns();
        elapsed += t1 - t0;
    }
    printf("CHECKSUM=%" PRId64 "\n", checksum);
    printf("NS_PER_ELEM=%.3f\n", (double)elapsed / (3.0 * 2.0 * (double)limit));
    return 0;
}
