// P01 - simple SGEMM correctness check: does the kernel match a CPU reference?
// The older version with all the options is check_sgemm_full.cu.
#include "sgemm.cuh"

#include <vector>

// TODO 1: CPU reference, C = A * B, row-major.
//   Which type should the accumulator be, if this is the answer you trust?

// TODO 2: compare two host arrays and return true if they match.
//   What happens to a relative error when the reference value is close to 0?

int main() {
    // TODO 3: pick M, N, K. Which bugs can a square matrix never show you?

    // TODO 4: fill A and B on the host (initialize_matrix), compute the reference.

    // TODO 5: allocate on the device, copy A and B over.
    //   What should C contain before the kernel runs?

    // TODO 6: call sgemm_naive(...), then copy C back.
    //   The launcher does not wait for the kernel. Does something here wait?

    // TODO 7: compare, print PASS or FAIL, free, return 0 only on PASS.

    fprintf(stderr, "check_sgemm: not written yet\n");
    return 1;
}
