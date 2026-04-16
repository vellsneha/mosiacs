import os
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import cv2

from selectPoints import load_or_select
from computeH import computeH, verify_homography
from warpImage import warpImage


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def show_images(imgs, titles, suptitle='', save_path=None):
    n = len(imgs)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6))
    if n == 1:
        axes = [axes]
    for ax, img, title in zip(axes, imgs, titles):
        ax.imshow(img.astype(np.uint8))
        ax.set_title(title, fontsize=12)
        ax.axis('off')
    if suptitle:
        fig.suptitle(suptitle, fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        print(f"[main] Saved figure -> {save_path}")
    plt.show()


def overlay_projected_points(img, original_pts, projected_pts, title='', save_path='homography_verification.png'):
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(img.astype(np.uint8))
    ax.scatter(original_pts[:, 0], original_pts[:, 1],
               c='lime', s=80, zorder=5, label='Original pts')
    ax.scatter(projected_pts[:, 0], projected_pts[:, 1],
               c='red', s=80, marker='x', linewidths=2,
               zorder=6, label='Projected pts (via H)')
    for i, (op, pp) in enumerate(zip(original_pts, projected_pts)):
        ax.plot([op[0], pp[0]], [op[1], pp[1]], 'w--', lw=0.8)
        ax.annotate(str(i+1), op, color='lime', fontsize=8,
                    xytext=(4, 4), textcoords='offset points')
    ax.legend(loc='lower right')
    ax.set_title(title)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    print(f"[main] Saved figure -> {save_path}")
    plt.show()


def run_mosaic(img1_path, img2_path, npy_prefix, n_points=8, label='', output_dir='.'):
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"  Mosaic: {label}  ({img1_path} -> {img2_path})")
    print(f"  Output directory: {output_dir}")
    print('='*60)

    img1 = load_image(img1_path)
    img2 = load_image(img2_path)

    show_images([img1, img2],
                [f'Image 1 ({img1_path})', f'Image 2 ({img2_path})'],
                suptitle=f'{label} - Input Images',
                save_path=os.path.join(output_dir, f'input_{label.replace(" ","_")}.png'))

    pts1, pts2 = load_or_select(
        img1, img2, save_prefix=npy_prefix, n_points=n_points, output_dir=output_dir
    )
    print(f"[main] Using {len(pts1)} point correspondences.")

    H = computeH(pts1, pts2)
    print(f"[main] Homography H:\n{H}")

    proj = verify_homography(H, pts1, pts2)
    overlay_projected_points(
        img2, pts2, proj,
        title=f'{label} - H Verification (green=truth, red=projected)',
        save_path=os.path.join(output_dir, 'homography_verification.png'),
    )

    print("[main] Warping image...")
    warpIm, mergeIm = warpImage(img1, img2, H)

    show_images(
        [img1, img2, warpIm, mergeIm],
        ['Image 1 (input)', 'Image 2 (reference)', 'Warped Image 1', 'Mosaic (mergeIm)'],
        suptitle=f'{label} - Results',
        save_path=os.path.join(output_dir, f'mosaic_{label.replace(" ","_")}.png'),
    )

    return warpIm, mergeIm, H


if __name__ == '__main__':

    print("\n[main] Which image pair would you like to stitch?")
    print("  [1] Pair 1:  1.jpg  +  2.jpg")
    print("  [2] Pair 2:  3.jpeg  +  4.jpeg")
    print("  [3] Pair 3:  custom_a.jpeg  +  custom_b.jpeg")
    print("  [4] Pair 4:  custom_c.jpeg  +  custom_d.jpeg")
    pair_choice = input("Enter the Pair number: ").strip() or '1'

    output_dir = os.path.join('output', f'pair{pair_choice}')

    if pair_choice == '1':
        img_a, img_b = 'images/1.jpg', 'images/2.jpg'
        npy_pfx = ('1', '2')
        pair_label = 'Pair 1'
    elif pair_choice == '2':
        img_a, img_b = 'images/3.jpeg', 'images/4.jpeg'
        npy_pfx = ('3', '4')
        pair_label = 'Pair 2'
    elif pair_choice == '3':
        img_a, img_b = 'images/custom_a.jpeg', 'images/custom_b.jpeg'
        npy_pfx = ('custom_a', 'custom_b')
        pair_label = 'Pair 3'
    elif pair_choice == '4':
        img_a, img_b = 'images/custom_c.jpg', 'images/custom_d.jpg'
        npy_pfx = ('custom_c', 'custom_d')
        pair_label = 'Pair 4'

    warpIm, mergeIm, H = run_mosaic(
        img1_path=img_a,
        img2_path=img_b,
        npy_prefix=npy_pfx,
        n_points=8,
        label=pair_label,
        output_dir=output_dir,
    )

    print(f"\n[main] Done. All figures saved under {output_dir}/")