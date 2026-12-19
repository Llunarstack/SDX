/* C99 image helpers for the SDX C ABI. Built as sdx_c; Python falls back to NumPy. */
#include <stdint.h>

#ifdef _WIN32
#define SDX_C_API __declspec(dllexport)
#else
#define SDX_C_API __attribute__((visibility("default")))
#endif

/* Rec.601 luma of packed uint8 RGB/RGBA. Returns 0 on success, -1 on bad args. */
SDX_C_API int sdx_c_mean_luma_u8(const unsigned char *hwc, int height, int width, int channels, double *out_mean) {
    if (!hwc || !out_mean || height <= 0 || width <= 0 || channels < 3) {
        return -1;
    }
    const int64_t n = (int64_t)height * (int64_t)width;
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const unsigned char *p = hwc + i * channels;
        sum += (77.0 * p[0] + 150.0 * p[1] + 29.0 * p[2] + 128.0) / 256.0;
    }
    *out_mean = sum / (double)n;
    return 0;
}
