import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

COLOURS = [
    'red', 'lime', 'cyan', 'magenta', 'yellow',
    'orange', 'white', 'deepskyblue', 'hotpink', 'chartreuse'
]


def select_points(img1, img2, save_prefix=('1', '2'), n_points=8, output_dir='.'):
    os.makedirs(output_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))
    ax1.imshow(img1);  ax1.set_title('Image 1 Click here first');  ax1.axis('off')
    ax2.imshow(img2);  ax2.set_title('Image 2 Click here second'); ax2.axis('off')
    fig.suptitle(
        f'Click {n_points} points in Image-1 then the SAME {n_points} in Image-2',
        fontsize=11
    )
    plt.tight_layout()

    pts1, pts2 = [], []

    print(f"\n[selectPoints] Click {n_points} points on the LEFT image (Image 1).")
    raw1 = plt.ginput(n_points, timeout=0, show_clicks=True)
    for i, (x, y) in enumerate(raw1):
        pts1.append([x, y])
        c = COLOURS[i % len(COLOURS)]
        ax1.plot(x, y, 'o', color=c, markersize=8)
        ax1.annotate(str(i + 1), (x, y), color=c,
                     fontsize=9, fontweight='bold',
                     xytext=(5, 5), textcoords='offset points')
    plt.draw()

    print(f"[selectPoints] Now click the SAME {n_points} points on the RIGHT image (Image 2).")
    raw2 = plt.ginput(n_points, timeout=0, show_clicks=True)
    for i, (x, y) in enumerate(raw2):
        pts2.append([x, y])
        c = COLOURS[i % len(COLOURS)]
        ax2.plot(x, y, 'o', color=c, markersize=8)
        ax2.annotate(str(i + 1), (x, y), color=c,
                     fontsize=9, fontweight='bold',
                     xytext=(5, 5), textcoords='offset points')

    patches = [mpatches.Patch(color=COLOURS[i % len(COLOURS)], label=f'Point {i+1}')
               for i in range(len(pts1))]
    fig.legend(handles=patches, loc='lower center', ncol=min(8, n_points),
               fontsize=8, title='Corresponding pairs')

    plt.draw()
    plt.pause(0.5)

    pts1 = np.array(pts1, dtype=np.float32)  
    pts2 = np.array(pts2, dtype=np.float32)

    p1 = os.path.join(output_dir, f"{save_prefix[0]}.npy")
    p2 = os.path.join(output_dir, f"{save_prefix[1]}.npy")
    np.save(p1, pts1)
    np.save(p2, pts2)
    print(f"[selectPoints] Saved {p1}  and  {p2}")

    plt.savefig(os.path.join(output_dir, 'selected_points.png'), dpi=100, bbox_inches='tight')
    plt.show()

    return pts1, pts2


def load_or_select(img1, img2, save_prefix=('1', '2'), n_points=8, output_dir='.'):
    f1 = os.path.join(output_dir, f"{save_prefix[0]}.npy")
    f2 = os.path.join(output_dir, f"{save_prefix[1]}.npy")

    if os.path.exists(f1) and os.path.exists(f2):
        choice = input(
            f"\nPre-generated point files {f1} / {f2} found.\n"
            "  [1] Use pre-generated points\n"
            "  [2] Select new points manually\n"
            "Enter 1 or 2: "
        ).strip()
        if choice == '1':
            pts1 = np.load(f1)
            pts2 = np.load(f2)
            print(f"[selectPoints] Loaded {f1} and {f2}  ({len(pts1)} points)")
            return pts1, pts2

    print("[selectPoints] Starting manual point selection …")
    return select_points(
        img1, img2, save_prefix=save_prefix, n_points=n_points, output_dir=output_dir
    )

# if __name__ == '__main__':
#     import cv2
#     img1 = cv2.cvtColor(cv2.imread('1.jpg'), cv2.COLOR_BGR2RGB)
#     img2 = cv2.cvtColor(cv2.imread('2.jpg'), cv2.COLOR_BGR2RGB)
#     pts1, pts2 = select_points(img1, img2, save_prefix=('1','2'), n_points=8)
#     print(pts1, pts2)

if __name__ == '__main__':
    import cv2
    img1 = cv2.cvtColor(cv2.imread('3.jpeg'), cv2.COLOR_BGR2RGB)
    img2 = cv2.cvtColor(cv2.imread('4.jpeg'), cv2.COLOR_BGR2RGB)
    pts1, pts2 = select_points(img1, img2, save_prefix=('3','4'), n_points=8)
    print(pts1, pts2)