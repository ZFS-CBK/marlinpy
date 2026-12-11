#include <memory.h>
#include <stdlib.h>

#define FLOAT double
#include <stdint.h>

#ifdef _MSC_VER
#define restrict __restrict
#endif

#define SIZE int64_t

#define STATUS_SUCCESS 0
#define STATUS_FAILED 1

#if (__GNUC__ && __x86_64__)
__attribute__((target_clones("avx2",
                             "default")))
#endif
int marlin_deconv_one_step(const FLOAT *restrict det_counts,
                           const FLOAT *restrict background,
                           FLOAT *restrict pixels_ratio,
                           const SIZE n_pixels,
                           const FLOAT *restrict trans,
                           const FLOAT *restrict weights,
                           const FLOAT *restrict weights_sum_angle,
                           FLOAT *restrict corr_map,
                           const SIZE n_angles,
                           FLOAT *image,
                           const SIZE n_batch)
{

    for (SIZE ibatch = 0; ibatch < n_batch; ibatch++)
    {
        for (SIZE idet = 0; idet < n_pixels; idet++)
        {
            FLOAT dot = 0;
            for (SIZE iang = 0; iang < n_angles; iang++)
                dot += trans[iang + n_angles * idet] * image[iang + n_angles * ibatch];
            pixels_ratio[idet + n_pixels * ibatch] =
                det_counts[idet + n_pixels * ibatch] / (dot + background[idet + n_pixels * ibatch]);
        }
    }

    for (SIZE i = 0; i < n_angles * n_batch; i++)
        corr_map[i] = 0;

    for (SIZE ibatch = 0; ibatch < n_batch; ibatch++)
        for (SIZE idet = 0; idet < n_pixels; idet++)
            for (SIZE iang = 0; iang < n_angles; iang++)
                corr_map[iang + n_angles * ibatch] +=
                    pixels_ratio[idet + n_pixels * ibatch] * weights[iang + n_angles * idet];

    for (SIZE ibatch = 0; ibatch < n_batch; ibatch++)
        for (SIZE iang = 0; iang < n_angles; iang++)
            image[iang + n_angles * ibatch] *= corr_map[iang + n_angles * ibatch] / weights_sum_angle[iang];

    return STATUS_SUCCESS;
}

/**
 * @param pixels: array n_batch x [n_pixels] of counts
 * @param background: array n_batch x [n_pixels] of background counts
 * @param n_pixels: number of pixels
 * @param trans: array n_pixels x [n_angles] with transmission
 * @param weights: array n_pixels x [n_angles] with transmission weights
 * @param n_angles: number of viewing angles (spatial pixels)
 * @param n_iterations: number of iterations
 * @param image: array n_batch x [n_angles] output image
 * @param n_batch: batch size (different counts, but for the same area in the
 * sky)
 */

int marlin_deconv(const FLOAT *restrict pixels,
                  const FLOAT *restrict background,
                  const SIZE n_pixels,
                  const FLOAT *restrict trans,
                  const FLOAT *restrict weights,
                  const SIZE n_angles,
                  const SIZE n_iterations,
                  FLOAT *image,
                  const SIZE n_batch)
{

    int status = STATUS_SUCCESS;

    FLOAT *weights_sum_angle = (FLOAT *)malloc(sizeof(FLOAT) * n_angles);
    FLOAT *corr_map = (FLOAT *)malloc(sizeof(FLOAT) * n_angles * n_batch);
    FLOAT *pixels_ratio = (FLOAT *)malloc(sizeof(FLOAT) * n_pixels * n_batch);

    if (!weights_sum_angle || !corr_map || !pixels_ratio)
    {
        status = STATUS_FAILED;
        goto cleanup;
    }

    // calculate the weights summed along pixels axis
    for (SIZE iang = 0; iang < n_angles; iang++)
    {
        weights_sum_angle[iang] = 0;
        for (SIZE idet = 0; idet < n_pixels; idet++)
        {
            weights_sum_angle[iang] += weights[iang + n_angles * idet];
        }
    }

    for (SIZE nit = 0; nit < n_iterations; nit++)
    {
        status = marlin_deconv_one_step(pixels, background, pixels_ratio, n_pixels, trans, weights, weights_sum_angle,
                                        corr_map, n_angles, image, n_batch);

        if (status != STATUS_SUCCESS)
            goto cleanup;
    }

cleanup:

    if (weights_sum_angle)
        free(weights_sum_angle);
    if (corr_map)
        free(corr_map);
    if (pixels_ratio)
        free(pixels_ratio);

    return status;
}
