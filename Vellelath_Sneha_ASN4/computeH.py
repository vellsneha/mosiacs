import numpy as np


def normalize_points(pts):
    centroid = pts.mean(axis=0)
    shifted = pts - centroid
    mean_dist = np.mean(np.linalg.norm(shifted, axis=1))
    scale = np.sqrt(2) / (mean_dist + 1e-8)

    T = np.array([
        [scale,  0,     -scale * centroid[0]],
        [0,      scale, -scale * centroid[1]],
        [0,      0,      1                  ]
    ], dtype=np.float64)

    pts_h = np.column_stack([pts, np.ones(len(pts))])
    pts_norm = (T @ pts_h.T).T

    return pts_norm[:, :2], T


def build_A_matrix(pts1_n, pts2_n):
    N = len(pts1_n)
    A = np.zeros((2 * N, 9), dtype=np.float64)

    for i, ((x1, y1), (x2, y2)) in enumerate(zip(pts1_n, pts2_n)):
        A[2*i]     = [-x1, -y1, -1,   0,   0,  0,  x2*x1, x2*y1, x2]
        A[2*i + 1] = [  0,   0,  0, -x1, -y1, -1,  y2*x1, y2*y1, y2]

    return A


def computeH(t1, t2):
    assert len(t1) == len(t2) and len(t1) >= 4, "Need at least 4 corresponding point pairs."

    t1 = np.array(t1, dtype=np.float64)
    t2 = np.array(t2, dtype=np.float64)

    pts1_n, T1 = normalize_points(t1)
    pts2_n, T2 = normalize_points(t2)

    A = build_A_matrix(pts1_n, pts2_n)

    _, _, Vt = np.linalg.svd(A)
    h = Vt[-1]
    H_norm = h.reshape(3, 3)

    H = np.linalg.inv(T2) @ H_norm @ T1
    H = H / H[2, 2]

    return H


def verify_homography(H, pts1, pts2):
    pts1_h = np.column_stack([pts1, np.ones(len(pts1))])
    proj = (H @ pts1_h.T).T
    proj = proj[:, :2] / proj[:, 2:3]

    errors = np.linalg.norm(proj - pts2, axis=1)
    print(f"[computeH] Reprojection errors (pixels): mean={errors.mean():.2f}  max={errors.max():.2f}")
    return proj

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    import cv2

    img1 = cv2.cvtColor(cv2.imread('1.jpg'), cv2.COLOR_BGR2RGB)
    img2 = cv2.cvtColor(cv2.imread('2.jpg'), cv2.COLOR_BGR2RGB)

    pts1 = np.load('1.npy')
    pts2 = np.load('2.npy')

    H = computeH(pts1, pts2)
    print("H =\n", H)

    projected = verify_homography(H, pts1, pts2)

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(img2)
    ax.scatter(pts2[:, 0],      pts2[:, 1],      c='lime', s=80, label='Clicked pts2 (truth)')
    ax.scatter(projected[:, 0], projected[:, 1], c='red',  s=80, marker='x', linewidths=2, label='Projected from pts1 via H')
    for i in range(len(pts2)):
        ax.plot([pts2[i,0], projected[i,0]], [pts2[i,1], projected[i,1]], 'w--', lw=0.8)
    ax.legend()
    ax.set_title('Homography Verification — green=truth, red=projected')
    ax.axis('off')
    plt.tight_layout()
    plt.show()