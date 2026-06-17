"""
Table 1 (exo->ego fidelity) metrics: PSNR / SSIM / LPIPS (full-reference, gen vs GT)
+ FID (distribution, gen set vs GT set). Operates over a set of take dirs each
containing a generated video and a GT video.

Usage:
  python compute_table1_metrics.py --root <infer_dir> --gen out.mp4 --gt out_gt.mp4 \
         --n_frames 33 --max_takes 20
"""
import argparse, os, glob, tempfile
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
    ap.add_argument("--n_frames", type=int, default=33, help="frames to evaluate AFTER skip_frames")
    ap.add_argument("--skip_frames", type=int, default=0, help="drop the first k frames (GT-conditioning anchor + early influenced frames)")
    ap.add_argument("--max_takes", type=int, default=20)
    ap.add_argument("--crop_right", action="store_true", help="crop right half of gen (e.g. EgoX exo|ego canvas)")
    ap.add_argument("--fid", action="store_true", help="also compute FID (slower)")
    ap.add_argument("--clip_i", action="store_true", help="also compute CLIP-I (gen vs GT image similarity)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lp = lpips.LPIPS(net='alex').to(dev).eval()
    clip_model = clip_proc = None
    if args.clip_i:
        from transformers import CLIPModel, CLIPProcessor
        clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(dev).eval()
        clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    CI = []

    def clip_img_emb(arr_uint8):
        import PIL.Image
        inp = clip_proc(images=PIL.Image.fromarray(arr_uint8), return_tensors="pt").to(dev)
        with torch.no_grad():
            e = clip_model.get_image_features(**inp)
        return e / e.norm(dim=-1, keepdim=True)

    take_dirs = sorted([d for d in glob.glob(os.path.join(args.root, "*")) if os.path.isdir(d)])
    take_dirs = [d for d in take_dirs if os.path.exists(os.path.join(d, args.gen)) and os.path.exists(os.path.join(d, args.gt))]
    if args.max_takes: take_dirs = take_dirs[:args.max_takes]
    print(f"{len(take_dirs)} takes")

    P, S, L = [], [], []
    gen_all_dir = tempfile.mkdtemp(); gt_all_dir = tempfile.mkdtemp(); fid_i = 0
    for d in take_dirs:
        g = read_frames(os.path.join(d, args.gen), args.skip_frames + args.n_frames)
        t = read_frames(os.path.join(d, args.gt), args.skip_frames + args.n_frames)
        g = g[args.skip_frames:]; t = t[args.skip_frames:]
        n = min(len(g), len(t))
        for i in range(n):
            gi, ti = g[i], t[i]
            if args.crop_right:
                gi = gi[:, gi.shape[1]//2:, :]
            if gi.shape != ti.shape:
                gi = cv2.resize(gi, (ti.shape[1], ti.shape[0]))
            P.append(psnr_fn(ti, gi, data_range=255))
            S.append(ssim_fn(ti, gi, channel_axis=2, data_range=255))
            ga = torch.from_numpy(gi).permute(2,0,1).float().unsqueeze(0).to(dev)/127.5 - 1
            ta = torch.from_numpy(ti).permute(2,0,1).float().unsqueeze(0).to(dev)/127.5 - 1
            with torch.no_grad():
                L.append(lp(ga, ta).item())
            if args.clip_i:
                CI.append(torch.sum(clip_img_emb(gi) * clip_img_emb(ti)).item())
            if args.fid:
                cv2.imwrite(os.path.join(gen_all_dir, f"{fid_i:06d}.png"), cv2.cvtColor(gi, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(gt_all_dir, f"{fid_i:06d}.png"), cv2.cvtColor(ti, cv2.COLOR_RGB2BGR))
                fid_i += 1
        print(f"  {os.path.basename(d)}: PSNR {np.mean(P[-n:]):.2f} SSIM {np.mean(S[-n:]):.3f} LPIPS {np.mean(L[-n:]):.3f}")

    print("\n==== Table 1 row ====")
    ci = f"  CLIP-I {np.mean(CI):.4f}" if args.clip_i else ""
    print(f"PSNR {np.mean(P):.2f}  SSIM {np.mean(S):.4f}  LPIPS {np.mean(L):.4f}{ci}  (frames={len(P)})")
    if args.fid:
        from pytorch_fid.fid_score import calculate_fid_given_paths
        fid = calculate_fid_given_paths([gt_all_dir, gen_all_dir], 50, dev, 2048)
        print(f"FID {fid:.2f}")


if __name__ == "__main__":
    main()
