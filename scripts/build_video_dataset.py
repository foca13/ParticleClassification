"""Build the video-crop dataset from all cytoplasmic recordings.

Produces, for each requested output crop size:
  video_crops_{crop_size}.npz  — compressed archive containing tracks CSV,
                                  frame_rate, and float32 crops of shape
                                  (N, crop_size, crop_size).

Crops are extracted at a physically-consistent size (--physical-crop-size µm)
using the per-recording pixel spacing from TIF metadata, then resized to the
requested output size.  This ensures crops cover the same physical area across
recordings with different pixel spacings.

Also writes:
  tracks.csv  — tracks from ALL recordings with a Tracks.xml (no TIF required),
                with a metadata comment header; used by the graph-only training mode.

Usage
-----
    python scripts/build_video_dataset.py
    python scripts/build_video_dataset.py --base data/cytoplasmic --crop-size 20 --frame-rate 10
    python scripts/build_video_dataset.py --exclude 13
    python scripts/build_video_dataset.py --physical-crop-size 0.72 --crop-size 20
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from trajan.video_crops import build_video_crops_dataset, build_tracks_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="data/cytoplasmic", help="root data directory")
    parser.add_argument("--crop-size", type=int, nargs="+", default=[20],
                        help="output crop side length(s) in pixels; one npz per size (default: 20)")
    parser.add_argument("--physical-crop-size", type=float, default=0.72,
                        help="physical crop size in µm; extraction uses round(physical/spacing) px "
                             "per recording and resizes to --crop-size (default: 0.72 = 20px × 0.036µm/px)")
    parser.add_argument("--frame-rate", type=float, default=None,
                        help="recording frame rate in Hz (stored in output files)")
    parser.add_argument("--exclude", nargs="+", default=None, metavar="DIR",
                        help="recording directory names to exclude (e.g. --exclude 13)")
    args = parser.parse_args()

    base_dir = pathlib.Path(args.base)
    if not base_dir.is_dir():
        sys.exit(f"Directory not found: {base_dir}")

    exclude = args.exclude or []
    if exclude:
        print(f"Excluding recording directories: {exclude}")

    # ------------------------------------------------------------------
    # tracks.csv  (XML-only, no TIF required)
    # ------------------------------------------------------------------
    print(f"\nBuilding tracks.csv from {base_dir} ...")
    df_tracks = build_tracks_dataset(base_dir, exclude_dirs=exclude, frame_rate=args.frame_rate)

    if df_tracks.empty:
        sys.exit("No detections found — check that XML files are present.")

    csv_path = base_dir / "tracks.csv"
    df_tracks.save_csv(csv_path, source="cytoplasmic")
    print(f"\nSaved {len(df_tracks):,} detections across {df_tracks['set'].nunique()} recordings → {csv_path}")
    print("\nDetections per class (tracks.csv):")
    for ptype, grp in df_tracks.groupby("type"):
        print(f"  {ptype:<30s}  {len(grp):6,d}  ({grp['set'].nunique()} recordings)")

    # ------------------------------------------------------------------
    # video_crops_{size}.npz  (TIF + XML required)
    # ------------------------------------------------------------------
    for crop_size in args.crop_size:
        print(f"\n{'='*60}")
        print(f"Building video_crops_{crop_size}.npz from {base_dir} ...")
        df, crops = build_video_crops_dataset(
            base_dir,
            crop_size=crop_size,
            physical_crop_size=args.physical_crop_size,
            frame_rate=args.frame_rate,
            exclude_dirs=exclude,
        )

        if df.empty:
            print(f"  No detections found for crop size {crop_size} — skipping.")
            continue

        out_path = base_dir / "video_crops" / f"video_crops_{crop_size}.npz"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.save_npz(out_path, crops=crops)

        print(f"\nSaved {len(df):,} detections across {df['set'].nunique()} recordings → {out_path}")
        if args.frame_rate is not None:
            print(f"  frame_rate  : {args.frame_rate} Hz")
        print(f"  crops shape : {crops.shape}  dtype: {crops.dtype}")
        print("\nDetections per class:")
        for ptype, grp in df.groupby("type"):
            print(f"  {ptype:<30s}  {len(grp):6,d}  ({grp['set'].nunique()} recordings)")


if __name__ == "__main__":
    main()
