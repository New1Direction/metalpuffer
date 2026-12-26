// Runs one arm's kernel over a pool of problems in shared memory.
//   kernel_host SHARED_FILE POOL PASSES      (the operation and LAB_M, LAB_K, LAB_N are compiled in)
// Layout of the file: every A, then B, then every C. The evaluator writes A and B before each
// batch and reads C after it. The kernel is linked in from a separate object file.
//
// B is a long strip and pass p uses the window that starts p steps along it, so every pass asks new
// questions of the same A. Every answer has a place of its own. An earlier pass's answer is
// useless for this one, and one skipped call leaves one empty place.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "lab_host.h"
#include "lab_kernel.h"

static float *A, *B, *C;
static long pool, most;

static int run(const char *args, char *reply, size_t cap) {
    (void)reply, (void)cap;
    const long passes = lab_long(args, "passes", 1);
    if (passes < 1 || passes > most) return 1;
    for (long p = 0; p < passes; ++p)
        for (long i = 0; i < pool; ++i) {
#ifdef LAB_DOT
            lab_dot(A + i * LAB_K, B + 16 * p, C + p * pool + i);
#else
            lab_gemm(A + i * LAB_M * LAB_K, B + p * LAB_N, C + (p * pool + i) * LAB_M * LAB_N);
#endif
        }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 4) return fputs("usage: kernel_host SHARED_FILE POOL PASSES\n", stderr), 2;
    pool = strtol(argv[2], NULL, 10), most = strtol(argv[3], NULL, 10);
    const int fd = open(argv[1], O_RDWR);
    struct stat s;
    if (fd < 0 || fstat(fd, &s)) return perror(argv[1]), 2;
#ifdef LAB_DOT
    const size_t a = (size_t)pool * LAB_K, b = LAB_K + 16 * (size_t)most, c = (size_t)(pool * most);
#else
    const size_t a = (size_t)pool * LAB_M * LAB_K, b = ((size_t)LAB_K + (size_t)most) * LAB_N, c = (size_t)(pool * most) * LAB_M * LAB_N;
#endif
    if ((size_t)s.st_size != (a + b + c) * sizeof(float)) return fputs("wrong file size\n", stderr), 2;
    A = mmap(NULL, (size_t)s.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (A == MAP_FAILED) return perror("mmap"), 2;
    B = A + a, C = B + b;
    return lab_serve("{}", run);
}
