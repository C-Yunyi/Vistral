"""
FVD (content-debiased, I3D) between a generated video folder and a GT video folder,
using cd-fvd. For 30s clips we sample 16 frames spread across the full clip so FVD
reflects the whole sequence (incl. long-range drift), identically for gen and GT.
"""
import argparse
from cdfvd import fvd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_dir", required=True)
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--resolution", type=int, default=224)
    ap.add_argument("--sequence_length", type=int, default=16)
    ap.add_argument("--sample_every_n_frames", type=int, default=1,
                    help="cd-fvd standard: 16 consecutive frames (stride 1). Larger strides "
                         "can collapse I3D's temporal dim -> avg_pool3d error.")
    args = ap.parse_args()

    # n_fake='full' => single pass over all available videos. A finite int makes
    # cd-fvd cycle the loader until it collects that many samples (infinite-loop
    # with a small set), so use 'full' like n_real.
    ev = fvd.cdfvd("i3d", n_real="full", n_fake="full", device="cuda")

    def loader(path):
        return ev.load_videos(
            path, data_type="video_folder",
            resolution=args.resolution,
            sequence_length=args.sequence_length,
            sample_every_n_frames=args.sample_every_n_frames,
            num_workers=4, batch_size=16,
        )

    print(f"[FVD] real (GT)  <- {args.gt_dir}", flush=True)
    ev.compute_real_stats(loader(args.gt_dir))
    print(f"[FVD] fake (gen) <- {args.gen_dir}", flush=True)
    ev.compute_fake_stats(loader(args.gen_dir))

    score = ev.compute_fvd_from_stats()
    print("\n==== FVD ====")
    print(f"FVD {score:.2f}  (seq_len={args.sequence_length}, stride={args.sample_every_n_frames}, res={args.resolution})")


if __name__ == "__main__":
    main()
