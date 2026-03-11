import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import torch
import torchaudio

from av_bench.evaluate import evaluate
from av_bench.extract import extract
from extract_video import extract as extract_video_features


def get_duration_sec(path: Path) -> float:
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        duration = float(result.stdout.strip())
        if duration > 0:
            return duration
    except Exception:
        pass

    waveform, sr = torchaudio.load(path)
    if sr <= 0:
        raise RuntimeError(f"Invalid sample rate for {path}")
    return waveform.shape[1] / sr


def list_audio_files(audio_dir: Path) -> list[Path]:
    files = list(audio_dir.glob("*.wav")) + list(audio_dir.glob("*.flac"))
    return sorted(files, key=lambda p: p.stem)


def list_video_files(video_dir: Path) -> list[Path]:
    exts = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
    files = [p for p in video_dir.glob("*") if p.suffix.lower() in exts and p.is_file()]
    return sorted(files, key=lambda p: p.stem)


def stem_intersection(video_dir: Path, gt_audio_dir: Path, pred_audio_dir: Path) -> list[str]:
    video_stems = {p.stem for p in list_video_files(video_dir)}
    gt_stems = {p.stem for p in list_audio_files(gt_audio_dir)}
    pred_stems = {p.stem for p in list_audio_files(pred_audio_dir)}
        
    return sorted(video_stems & gt_stems & pred_stems)


def transform_audio(in_path: Path, out_path: Path, mode: str) -> None:
    waveform, sr = torchaudio.load(in_path)

    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)

    if mode == "mono":
        if waveform.shape[0] == 1:
            out = waveform
        else:
            out = waveform.mean(dim=0, keepdim=True)
    elif mode == "left":
        if waveform.shape[0] == 1:
            out = waveform
        else:
            out = waveform[0:1, :]
    elif mode == "right":
        if waveform.shape[0] == 1:
            out = waveform
        else:
            out = waveform[1:2, :]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(out_path), out, sr)


def prepare_audio_views(src_dir: Path, stems: list[str], dst_root: Path, prefix: str) -> dict[str, Path]:
    out_dirs = {
        "mono": dst_root / f"{prefix}_mono",
        "left": dst_root / f"{prefix}_left",
        "right": dst_root / f"{prefix}_right",
    }
    for out_dir in out_dirs.values():
        out_dir.mkdir(parents=True, exist_ok=True)

    for stem in stems:
        src_path = None
        wav_path = src_dir / f"{stem}.wav"
        flac_path = src_dir / f"{stem}.flac"
        if wav_path.exists():
            src_path = wav_path
        elif flac_path.exists():
            src_path = flac_path
        else:
            continue

        transform_audio(src_path, out_dirs["mono"] / f"{stem}.wav", mode="mono")
        transform_audio(src_path, out_dirs["left"] / f"{stem}.wav", mode="left")
        transform_audio(src_path, out_dirs["right"] / f"{stem}.wav", mode="right")

    return out_dirs


def prepare_video_subset(video_dir: Path, stems: list[str], dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)

    video_map = {p.stem: p for p in list_video_files(video_dir)}
    for stem in stems:
        src = video_map.get(stem)
        if src is None:
            continue
        dst = dst_dir / f"{stem}.mp4"
        if dst.exists():
            continue

        shutil.copy2(src, dst)

    return dst_dir


def run_audio_extract(audio_dir: Path,
                      cache_dir: Path,
                      audio_length: float,
                      batch_size: int,
                      num_workers: int,
                      device: str,
                      skip_video_related: bool,
                      skip_clap: bool,
                      recompute: bool) -> None:
    if cache_dir.exists() and recompute:
        shutil.rmtree(cache_dir)

    if cache_dir.exists() and (cache_dir / "passt_features_embed.pth").exists() and not recompute:
        return

    extract(
        audio_path=audio_dir,
        output_path=cache_dir,
        audio_length=audio_length,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
        skip_video_related=skip_video_related,
        skip_clap=skip_clap,
    )


def run_video_extract(video_dir: Path,
                      gt_cache_dir: Path,
                      audio_length: float,
                      gt_batch_size: int,
                      num_workers: int,
                      recompute: bool) -> None:
    sync_path = gt_cache_dir / "synchformer_video.pth"
    ib_path = gt_cache_dir / "imagebind_video.pth"

    if recompute:
        if sync_path.exists():
            sync_path.unlink()
        if ib_path.exists():
            ib_path.unlink()

    if sync_path.exists() and ib_path.exists() and not recompute:
        return

    args = SimpleNamespace(
        video_path=video_dir,
        gt_audio=None,
        gt_cache=gt_cache_dir,
        audio_length=audio_length,
        num_workers=num_workers,
        gt_batch_size=gt_batch_size,
    )
    extract_video_features(args)


def average_metric_dict(metrics_a: dict, metrics_b: dict) -> dict:
    keys = sorted(set(metrics_a.keys()) & set(metrics_b.keys()))
    return {k: float((metrics_a[k] + metrics_b[k]) / 2.0) for k in keys}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="FAIR-Play evaluation helper for av-benchmark")
    parser.add_argument("--video_dir", type=Path, required=True, help="Original videos directory")
    parser.add_argument("--gt_audio_dir", type=Path, required=True, help="Ground-truth stereo audio directory")
    parser.add_argument("--pred_audio_dir", type=Path, required=True, help="Predicted stereo audio directory")
    parser.add_argument("--work_dir", type=Path, default=Path("./eval_fairplay_case"))
    parser.add_argument("--audio_length", type=float, default=None, help="Clip length used by av-benchmark")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--gt_batch_size", type=int, default=1)
    parser.add_argument("--pred_batch_size", type=int, default=64)
    parser.add_argument("--file_limit", type=int, default=0, help="0 means evaluate all matched files")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    if not args.video_dir.exists():
        raise FileNotFoundError(f"video_dir not found: {args.video_dir}")
    if not args.gt_audio_dir.exists():
        raise FileNotFoundError(f"gt_audio_dir not found: {args.gt_audio_dir}")
    if not args.pred_audio_dir.exists():
        raise FileNotFoundError(f"pred_audio_dir not found: {args.pred_audio_dir}")

    stems = stem_intersection(args.video_dir, args.gt_audio_dir, args.pred_audio_dir)
    if not stems:
        raise RuntimeError("No overlapping stems across video, gt_audio, and pred_audio.")

    if args.file_limit > 0:
        stems = stems[:args.file_limit]
        if not stems:
            raise RuntimeError("file_limit produced empty matched set.")

    work_dir = args.work_dir
    prep_dir = work_dir / "preprocessed"
    cache_dir = work_dir / "cache"
    video_subset_dir = prep_dir / "videos_subset"
    prep_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if args.recompute and video_subset_dir.exists():
        shutil.rmtree(video_subset_dir)

    # Infer audio length from the first matched video if not provided.
    audio_length = args.audio_length
    if audio_length is None:
        first_video = args.video_dir / f"{stems[0]}.mp4"
        if not first_video.exists():
            first_video = next((p for p in list_video_files(args.video_dir) if p.stem == stems[0]), None)
        if first_video is None:
            raise RuntimeError("Unable to infer audio_length from matched videos.")
        audio_length = get_duration_sec(first_video)

    print(f"Matched samples selected for evaluation: {len(stems)}")
    print(f"Using audio_length={audio_length:.3f}s")

    gt_views = prepare_audio_views(args.gt_audio_dir, stems, prep_dir, prefix="gt")
    pred_views = prepare_audio_views(args.pred_audio_dir, stems, prep_dir, prefix="pred")
    eval_video_dir = prepare_video_subset(args.video_dir, stems, video_subset_dir)

    # 1) AV alignment/synchronization using generated mono + original videos.
    sync_gt_cache = cache_dir / "sync_gt"
    sync_pred_cache = cache_dir / "sync_pred"
    run_audio_extract(
        audio_dir=gt_views["mono"],
        cache_dir=sync_gt_cache,
        audio_length=audio_length,
        batch_size=args.gt_batch_size,
        num_workers=args.num_workers,
        device=args.device,
        skip_video_related=True,
        skip_clap=True,
        recompute=args.recompute,
    )
    run_video_extract(
        video_dir=eval_video_dir,
        gt_cache_dir=sync_gt_cache,
        audio_length=audio_length,
        gt_batch_size=args.gt_batch_size,
        num_workers=args.num_workers,
        recompute=args.recompute,
    )
    run_audio_extract(
        audio_dir=pred_views["mono"],
        cache_dir=sync_pred_cache,
        audio_length=audio_length,
        batch_size=args.pred_batch_size,
        num_workers=args.num_workers,
        device=args.device,
        skip_video_related=False,
        skip_clap=True,
        recompute=args.recompute,
    )
    sync_metrics = evaluate(
        gt_audio_cache=sync_gt_cache,
        pred_audio_cache=sync_pred_cache,
        is_paired=True,
        num_samples=1,
        skip_video_related=False,
        skip_clap=True,
    )
    sync_report = {
        "IB-Score": sync_metrics.get("IB-Score"),
        "DeSync": sync_metrics.get("DeSync"),
    }

    # 2a) Audio quality (mono): average L/R for both GT and prediction.
    mono_gt_cache = cache_dir / "mono_gt"
    mono_pred_cache = cache_dir / "mono_pred"
    run_audio_extract(
        audio_dir=gt_views["mono"],
        cache_dir=mono_gt_cache,
        audio_length=audio_length,
        batch_size=args.gt_batch_size,
        num_workers=args.num_workers,
        device=args.device,
        skip_video_related=True,
        skip_clap=True,
        recompute=args.recompute,
    )
    run_audio_extract(
        audio_dir=pred_views["mono"],
        cache_dir=mono_pred_cache,
        audio_length=audio_length,
        batch_size=args.pred_batch_size,
        num_workers=args.num_workers,
        device=args.device,
        skip_video_related=True,
        skip_clap=True,
        recompute=args.recompute,
    )
    mono_metrics = evaluate(
        gt_audio_cache=mono_gt_cache,
        pred_audio_cache=mono_pred_cache,
        is_paired=True,
        num_samples=1,
        skip_video_related=True,
        skip_clap=True,
    )

    # 2b) Audio quality (stereo): evaluate L and R separately, then average metrics.
    left_gt_cache = cache_dir / "left_gt"
    left_pred_cache = cache_dir / "left_pred"
    run_audio_extract(
        audio_dir=gt_views["left"],
        cache_dir=left_gt_cache,
        audio_length=audio_length,
        batch_size=args.gt_batch_size,
        num_workers=args.num_workers,
        device=args.device,
        skip_video_related=True,
        skip_clap=True,
        recompute=args.recompute,
    )
    run_audio_extract(
        audio_dir=pred_views["left"],
        cache_dir=left_pred_cache,
        audio_length=audio_length,
        batch_size=args.pred_batch_size,
        num_workers=args.num_workers,
        device=args.device,
        skip_video_related=True,
        skip_clap=True,
        recompute=args.recompute,
    )
    left_metrics = evaluate(
        gt_audio_cache=left_gt_cache,
        pred_audio_cache=left_pred_cache,
        is_paired=True,
        num_samples=1,
        skip_video_related=True,
        skip_clap=True,
    )

    right_gt_cache = cache_dir / "right_gt"
    right_pred_cache = cache_dir / "right_pred"
    run_audio_extract(
        audio_dir=gt_views["right"],
        cache_dir=right_gt_cache,
        audio_length=audio_length,
        batch_size=args.gt_batch_size,
        num_workers=args.num_workers,
        device=args.device,
        skip_video_related=True,
        skip_clap=True,
        recompute=args.recompute,
    )
    run_audio_extract(
        audio_dir=pred_views["right"],
        cache_dir=right_pred_cache,
        audio_length=audio_length,
        batch_size=args.pred_batch_size,
        num_workers=args.num_workers,
        device=args.device,
        skip_video_related=True,
        skip_clap=True,
        recompute=args.recompute,
    )
    right_metrics = evaluate(
        gt_audio_cache=right_gt_cache,
        pred_audio_cache=right_pred_cache,
        is_paired=True,
        num_samples=1,
        skip_video_related=True,
        skip_clap=True,
    )

    stereo_avg_metrics = average_metric_dict(left_metrics, right_metrics)

    report = {
        "settings": {
            "video_dir": str(args.video_dir),
            "eval_video_dir": str(eval_video_dir),
            "gt_audio_dir": str(args.gt_audio_dir),
            "pred_audio_dir": str(args.pred_audio_dir),
            "work_dir": str(work_dir),
            "num_matched_samples": len(stems),
            "file_limit": args.file_limit,
            "audio_length": audio_length,
        },
        "av_alignment_sync": sync_report,
        "audio_quality_mono": mono_metrics,
        "audio_quality_stereo_left": left_metrics,
        "audio_quality_stereo_right": right_metrics,
        "audio_quality_stereo_avg": stereo_avg_metrics,
    }

    report_path = work_dir / "fairplay_case_metrics.json"
    write_json(report_path, report)

    print("\n=== FAIR-Play evaluation summary ===")
    print(f"IB-Score: {sync_report.get('IB-Score')}")
    print(f"DeSync : {sync_report.get('DeSync')}")

    for key in ["FD-VGG", "FD-PANN", "FD-PASST", "KL-PANNS-softmax", "KL-PASST-softmax"]:
        if key in mono_metrics:
            print(f"Mono {key}: {mono_metrics[key]:.6f}")
        if key in stereo_avg_metrics:
            print(f"StereoAvg {key}: {stereo_avg_metrics[key]:.6f}")

    print(f"\nFull report saved to: {report_path}")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
