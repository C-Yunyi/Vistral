"""
Preemption-resilient Table-1 metrics (PSNR / SSIM / LPIPS [+ CLIP-I]).

Same protocol as compute_table1_metrics.py but caches per-take SUMS to a CSV so
that a preempted/restarted job resumes instead of recomputing from scratch.
The final aggregate is the frame-pooled mean (identical to the original script):
    PSNR = sum(psnr over all frames) / total_frames, etc.

CSV columns: take,frames,sum_psnr,sum_ssim,sum_lpips,sum_clip
(sum_clip is 0 and unused when --clip_i is off.)
"""
import argparse, os, glob, csv
import numpy as np, cv2, torch
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn
import lpips


def read_frames(path, n=None):
    c = cv2.VideoCapture(path); out = []
    while True:
        ok, f = c.read()
        if not ok: break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        if n and len(out) >= n: break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--gen", default="out.mp4")
    ap.add_argument("--gt", default="out_gt.mp4")
    ap.add_argument("--n_frames", type=int, default=33)
    ap.add_argument("--skip_frames", type=int, default=0)
    ap.add_argument("--max_takes", type=int, default=20)
    ap.add_argument("--crop_right", action="store_true")
    ap.add_argument("--clip_i", action="store_true")
    ap.add_argument("--csv", default=None, help="cache path (default <root>/table1_partial.csv)")
    args = ap.parse_args()

    csv_path = args.csv or os.path.join(args.root, "table1_partial.csv")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lp = lpips.LPIPS(net='alex').to(dev).eval()
    clip_model = clip_proc = None
    if args.clip_i:
        from transformers import CLIPModel, CLIPProcessor
        clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(dev).eval()
        clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    def clip_img_emb(arr_uint8):
        import PIL.Image
        inp = clip_proc(images=PIL.Image.fromarray(arr_uint8), return_tensors="pt").to(dev)
        with torch.no_grad():
            e = clip_model.get_image_features(**inp)
        return e / e.norm(dim=-1, keepdim=True)

    # load cache
    done = {}
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                done[row["take"]] = row
        print(f"[resume] {len(done)} takes already cached in {csv_path}", flush=True)

    take_dirs = sorted([d for d in glob.glob(os.path.join(args.root, "*")) if os.path.isdir(d)])
    take_dirs = [d for d in take_dirs
                 if os.path.exists(os.path.join(d, args.gen)) and os.path.exists(os.path.join(d, args.gt))]
    if args.max_takes: take_dirs = take_dirs[:args.max_takes]
    print(f"{len(take_dirs)} takes total", flush=True)

    new = not os.path.exists(csv_path)
    fcsv = open(csv_path, "a", newline="")
    w = csv.writer(fcsv)
    if new:
        w.writerow(["take", "frames", "sum_psnr", "sum_ssim", "sum_lpips", "sum_clip"]); fcsv.flush()

    for d in take_dirs:
        name = os.path.basename(d)
        if name in done:
            continue
        g = read_frames(os.path.join(d, args.gen), args.skip_frames + args.n_frames)
        t = read_frames(os.path.join(d, args.gt), args.skip_frames + args.n_frames)
        g = g[args.skip_frames:]; t = t[args.skip_frames:]
        n = min(len(g), len(t))
        sP = sS = sL = sC = 0.0
        for i in range(n):
            gi, ti = g[i], t[i]
            if args.crop_right:
                gi = gi[:, gi.shape[1]//2:, :]
            if gi.shape != ti.shape:
                gi = cv2.resize(gi, (ti.shape[1], ti.shape[0]))
            sP += psnr_fn(ti, gi, data_range=255)
            sS += ssim_fn(ti, gi, channel_axis=2, data_range=255)
            ga = torch.from_numpy(gi).permute(2,0,1).float().unsqueeze(0).to(dev)/127.5 - 1
            ta = torch.from_numpy(ti).permute(2,0,1).float().unsqueeze(0).to(dev)/127.5 - 1
            with torch.no_grad():
                sL += lp(ga, ta).item()
            if args.clip_i:
                sC += torch.sum(clip_img_emb(gi) * clip_img_emb(ti)).item()
        w.writerow([name, n, sP, sS, sL, sC]); fcsv.flush()
        print(f"  {name}: PSNR {sP/n:.2f} SSIM {sS/n:.3f} LPIPS {sL/n:.3f}"
              + (f" CLIP-I {sC/n:.4f}" if args.clip_i else ""), flush=True)
    fcsv.close()

    # aggregate (frame-pooled, identical to original)
    F = SP = SS = SL = SC = 0.0
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            fr = float(row["frames"]); F += fr
            SP += float(row["sum_psnr"]); SS += float(row["sum_ssim"])
            SL += float(row["sum_lpips"]); SC += float(row["sum_clip"])
    ci = f"  CLIP-I {SC/F:.4f}" if args.clip_i else ""
    print("\n==== Table 1 row ====")
    print(f"PSNR {SP/F:.2f}  SSIM {SS/F:.4f}  LPIPS {SL/F:.4f}{ci}  (frames={int(F)}, takes from cache)")


if __name__ == "__main__":
    main()
