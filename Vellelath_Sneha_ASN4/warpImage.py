import numpy as np
from scipy.ndimage import map_coordinates


def warpImage(inputIm, refIm, H):
    inputIm = inputIm.astype(np.float32)
    refIm = refIm.astype(np.float32)

    H_in,  W_in  = inputIm.shape[:2]
    H_ref, W_ref = refIm.shape[:2]

    corners_in = np.array([
        [0,    0,    1],
        [W_in, 0,    1],
        [W_in, H_in, 1],
        [0,    H_in, 1]
    ], dtype=np.float64).T

    corners_out = H @ corners_in
    corners_out = corners_out[:2] / corners_out[2]

    all_x = np.concatenate([corners_out[0], [0, W_ref]])
    all_y = np.concatenate([corners_out[1], [0, H_ref]])

    x_min, x_max = int(np.floor(all_x.min())), int(np.ceil(all_x.max()))
    y_min, y_max = int(np.floor(all_y.min())), int(np.ceil(all_y.max()))

    W_canvas = x_max - x_min
    H_canvas = y_max - y_min

    T_offset = np.array([
        [1, 0, -x_min],
        [0, 1, -y_min],
        [0, 0,  1     ]
    ], dtype=np.float64)

    H_inv = np.linalg.inv(T_offset @ H)

    col_coords, row_coords = np.meshgrid(
        np.arange(W_canvas), np.arange(H_canvas)
    )

    ones = np.ones_like(col_coords.ravel())
    canvas_h = np.vstack([col_coords.ravel(), row_coords.ravel(), ones])

    src_h = H_inv @ canvas_h
    src_x = src_h[0] / src_h[2]
    src_y = src_h[1] / src_h[2]

    warp_channels = []
    for c in range(3):
        sampled = map_coordinates(
            inputIm[:, :, c],
            [src_y, src_x],
            order=1,
            mode='constant',
            cval=0.0
        )
        warp_channels.append(sampled.reshape(H_canvas, W_canvas))

    warpIm_full = np.stack(warp_channels, axis=-1)

    valid = (
        (src_x >= 0) & (src_x < W_in) &
        (src_y >= 0) & (src_y < H_in)
    ).reshape(H_canvas, W_canvas)

    ref_ox = -x_min
    ref_oy = -y_min

    mergeIm = np.zeros((H_canvas, W_canvas, 3), dtype=np.float32)

    mergeIm[valid] = warpIm_full[valid]

    r_y1, r_y2 = ref_oy, ref_oy + H_ref
    r_x1, r_x2 = ref_ox, ref_ox + W_ref
    mergeIm[r_y1:r_y2, r_x1:r_x2] = refIm

    warpIm = np.zeros_like(refIm)
    src_r1 = max(ref_oy, 0);    src_r2 = min(ref_oy + H_ref, H_canvas)
    src_c1 = max(ref_ox, 0);    src_c2 = min(ref_ox + W_ref,  W_canvas)
    dst_r1 = src_r1 - ref_oy;   dst_r2 = src_r2 - ref_oy
    dst_c1 = src_c1 - ref_ox;   dst_c2 = src_c2 - ref_ox
    if src_r2 > src_r1 and src_c2 > src_c1:
        warpIm[dst_r1:dst_r2, dst_c1:dst_c2] = \
            warpIm_full[src_r1:src_r2, src_c1:src_c2]

    warpIm  = np.clip(warpIm,  0, 255).astype(np.uint8)
    mergeIm = np.clip(mergeIm, 0, 255).astype(np.uint8)

    return warpIm, mergeIm