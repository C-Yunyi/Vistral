"""Extract ~10 GT ego frames and render diffusion-style noised versions.

Forward (variance-preserving) noising:  x = sqrt(1-l)*x0 + sqrt(l)*eps,
with x0 in [-1,1], eps~N(0,1), l the noise-variance fraction (0=clean, 1=pure noise).
Saves per-frame clean PNGs, per-(frame,level) noised PNGs, and an overview grid.
"""
import os, argparse
import numpy as np
import imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont


def noise_image(x0_u8, l, rng):
    x0 = x0_u8.astype(np.float32) / 255.0 * 2 - 1
    eps = rng.standard_normal(x0.shape).astype(np.float32)
    x = np.sqrt(max(1 - l, 0.0)) * x0 + np.sqrt(l) * eps
    return np.clip((x + 1) / 2 * 255, 0, 255).astype(np.uint8)


def label(img_arr, text, h=18):
    """Add a small caption strip above an RGB array."""
    w = img_arr.shape[1]
    strip = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(strip)
    d.text((3, 3), text, fill=(0, 0, 0))
    return np.concatenate([np.array(strip), img_arr], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_frames", type=int, default=10)
    ap.add_argument("--levels", type=float, nargs="+",
                    default=[0.0, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    frames_dir = os.path.join(args.out_dir, "frames")
    noised_dir = os.path.join(args.out_dir, "noised")
    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(noised_dir, exist_ok=True)
    rng = np.random.RandomState(args.seed)

    r = iio.get_reader(args.video)
    total = r.count_frames()
    idxs = np.linspace(0, total - 1, args.n_frames).round().astype(int)
    print(f"{args.video}: {total} frames -> sampling {list(idxs)}")

    # grid cell size (downscaled for the overview)
    cw, ch = 200, 120
    rows = []
    for fi, idx in enumerate(idxs):
        f = r.get_data(int(idx))
        Image.fromarray(f).save(os.path.join(frames_dir, f"frame_{fi:02d}_idx{idx}.png"))
        cells = []
        for li, l in enumerate(args.levels):
            nimg = noise_image(f, float(l), rng)
            Image.fromarray(nimg).save(
                os.path.join(noised_dir, f"frame_{fi:02d}_l{l:.2f}.png"))
            cell = np.array(Image.fromarray(nimg).resize((cw, ch), Image.BILINEAR))
            cap = f"f{fi} l={l:.2f}" if fi == 0 else ""
            cells.append(label(cell, cap))
        rows.append(np.concatenate(cells, axis=1))
    r.close()

    grid = np.concatenate(rows, axis=0)
    out = os.path.join(args.out_dir, "grid_frames_x_noise.png")
    Image.fromarray(grid).save(out)
    print("saved", out, grid.shape)
    print(f"saved {len(idxs)} clean frames -> {frames_dir}")
    print(f"saved {len(idxs)*len(args.levels)} noised images -> {noised_dir}")


if __name__ == "__main__":
    main()
