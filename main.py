from __future__ import annotations

r"""
FriendlySplat 一键流程入口（按你最初 main.py 的 Step 0~4 注释补全）。

Step 0: 重建前准备（可选清理旧输出）
Step 1: 从视频抽帧（可选；也支持直接给图片目录）
Step 2: （可选）应用 mask（默认关闭）
Step 3: HLOC 特征提取/匹配 + SfM 稀疏重建，导出 COLMAP 场景到 data_dir/
Step 4: （可选）训练（默认开启）+ 评估（默认开启）

输出目录约定（与 README 一致）：
  data_dir/
    images/
    sparse/0/

命令行示例（按阶段，参数为本脚本当前默认值/常用值）：

Step 1 抽帧（当输入为 --video 时）：
  python main.py --start-from extract \                      # 从抽帧开始（复用 data_dir）
    --target-frames 150 \                                    # 默认 150
    --blur-threshold 30.0 \                                  # 默认 30.0
    --min-interval-s 0.5 --max-interval-s 2.0 \              # 默认 0.5/2.0
    --resize-max 1600                                        # 默认 1600

Step 2 掩码（可选，默认关闭）：
  python main.py --enable-masks \                             # 开启掩码应用
    --sfm-mask-dir manual/masks \                             # 默认 manual/masks（相对 data_dir）
    --sfm-mask-mode keep \                                    # 默认 keep
    --sfm-mask-output-dir _sfm_masked_images                  # 默认 _sfm_masked_images（相对 data_dir）

Step 3 SfM（等价于调用 fs-sfm）：
  fs-sfm \
    --input-image-dir <frames_or_masked_dir> \                # frames_dir 或 _sfm_masked_images
    --output-dir <data_dir> \                                 # SfM 输出目录
    --camera-model OPENCV \                                   # 默认 OPENCV
    --matching-method sequential \                            # 默认 sequential
    --feature-type superpoint_aachen \                        # 默认 superpoint_aachen
    --matcher-type superpoint+lightglue \                     # 默认 superpoint+lightglue
    --retrieval-type megaloc \                                # 默认 megaloc
    --num-matched 50 \                                        # 默认 50
    --use-single-camera-mode True                             # 默认 True

Step 4 3DGS 训练 + 评估（等价于调用 fs-train，默认开启，可用 --no-train 关闭）：
  fs-train \
    --io.data-dir <data_dir> \                                # required：包含 images/ 与 sparse/0
    --io.result-dir results \                                 # 默认 results
    --io.device cuda \                                        # 默认 cuda
    --io.seed 42 \                                            # 默认 42
    --io.export-splats \                                      # 导出 ply/sog（默认关闭，main.py 内会开启）
    --io.export-format ply \                                  # 默认 ply
    --io.export-steps <final_step> \                          # 建议等于 --optim.max-steps，只在最后导出一次
    --io.save-ckpt \                                          # 保存 checkpoint（默认关闭，main.py 内会开启）
    --io.save-steps <final_step> \                            # 建议等于 --optim.max-steps，只在最后保存一次
    --eval.enable \                                           # 开启评估（默认关闭，main.py 内会开启）
    --eval.eval-every-n 1 \                                   # 每步都评估（若只评最后一次设为 <final_step>）
    --eval.compute-lpips                                      # 开启 LPIPS 评估（离线环境需提前缓存权重），关闭用 --eval.no-compute-lpips

典型用法：
  python main.py --video /path/to.mp4 --data-dir /path/to/data --camera-model OPENCV
  python main.py --input-image-dir /path/to/frames --data-dir /path/to/data --camera-model OPENCV

默认会清理上次图片/重建缓存；如需保留，添加 --no-overwrite。
"""

import argparse
import datetime
import importlib
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_VIDEO_PATH = Path("./workspace/data/video/lab_test1.mp4")
DEFAULT_DATA_DIR = Path("./workspace/data")
DEFAULT_SFM_MASKED_IMAGES_DIR_REL = Path("_sfm_masked_images")
DEFAULT_MANUAL_MASK_DIR_REL = Path("manual/masks")


def _ensure_repo_root_on_syspath() -> None:
    # 允许直接在仓库根目录 `python main.py ...` 运行，
    # 而无需先 `pip install -e .`，以便能 import tools/... 与 friendly_splat/...
    repo_root = Path(__file__).resolve().parent
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)


def _str2bool(v):
    # argparse 辅助：兼容 True/False/1/0/yes/no 等写法
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in {"true", "1", "yes", "y", "t", "on"}:
        return True
    if s in {"false", "0", "no", "n", "f", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {v!r}")


def _safe_rmtree(path: Path) -> None:
    # 删除目录（不存在则忽略）
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        return


def _prepare_outputs(
    *,
    data_dir: Path,
    frames_dir: Path | None,
    overwrite: bool,
) -> None:
    # Step 0: 重建前准备（可选清理）
    #
    # - data_dir 里 images/sparse/_sfm_work 等是 SfM 的输出与中间文件
    # - frames_dir 是 Step 1 抽帧输出目录（仅当输入是 video 时才会清理）
    data_dir.mkdir(parents=True, exist_ok=True)
    if overwrite:
        for rel in ("images", "sparse", "_sfm_work", "stereo"):
            _safe_rmtree(data_dir / rel)
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)
        if overwrite:
            for ext in (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"):
                for p in frames_dir.glob(f"*{ext}"):
                    try:
                        p.unlink()
                    except OSError:
                        pass


def _run_shell(cmd: str, *, env: dict[str, str] | None = None) -> None:
    # 执行你自定义的外部命令（例如 mask 生成 / 训练）。
    # 注意：这里用 shell=True，是为了允许你直接传一整段命令字符串。
    cmd_stripped = str(cmd).strip()
    if not cmd_stripped:
        return
    print(f"[main] Running: {cmd_stripped}", flush=True)
    subprocess.run(cmd_stripped, shell=True, check=True, env=env)


def _require_modules(modules: list[str], *, hint: str) -> None:
    # 运行前检查依赖，避免执行到一半才报错。
    missing: list[str] = []
    for m in modules:
        try:
            importlib.import_module(m)
        except Exception:
            missing.append(m)
    if missing:
        raise SystemExit(f"Missing dependencies: {', '.join(missing)}. {hint}")


def _build_parser() -> argparse.ArgumentParser:
    _ensure_repo_root_on_syspath()
    from tools.sfm.hloc_utils import CameraModel

    parser = argparse.ArgumentParser(
        description="FriendlySplat end-to-end pipeline: (optional) video -> frames -> (optional) masks -> SfM."
    )

    pipeline = parser.add_argument_group("Pipeline")
    pipeline.add_argument(
        "--start-from",
        type=str,
        default="prepare",
        choices=["prepare", "extract", "mask", "sfm", "train"],
        help="指定从哪个阶段开始执行，并复用之前的输出。",
    )
    pipeline.add_argument(
        "--log-file",
        type=Path,
        default=Path("pipeline.log"),
        help="流水线计时日志文件（相对 data_dir；默认 pipeline.log）。",
    )

    io = parser.add_argument_group("I/O")
    io.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    overwrite_group = io.add_mutually_exclusive_group()
    overwrite_group.add_argument(
        "--overwrite",
        dest="overwrite",
        action="store_true",
        help="清理上次缓存（默认开启）。",
    )
    overwrite_group.add_argument(
        "--no-overwrite",
        dest="overwrite",
        action="store_false",
        help="不清理上次缓存。",
    )
    io.add_argument("--video", type=Path, default=None)
    io.add_argument("--input-image-dir", type=Path, default=None)
    io.add_argument("--frames-dir", type=Path, default=None)
    parser.set_defaults(overwrite=None)

    extract = parser.add_argument_group("Frame Extraction (Step 1)")
    extract.add_argument("--target-frames", type=int, default=150)
    extract.add_argument("--blur-threshold", type=float, default=30.0)
    extract.add_argument("--min-interval-s", type=float, default=0.5)
    extract.add_argument("--max-interval-s", type=float, default=2.0)
    extract.add_argument("--resize-max", type=int, default=1600)
    extract.add_argument(
        "--pause-after-extract",
        action="store_true",
        help="抽帧完成后直接退出，便于你用本地 GUI 手工做 mask。",
    )

    mask = parser.add_argument_group("Masks (Step 2, optional)")
    mask.add_argument(
        "--enable-masks",
        action="store_true",
        help="启用 Step 2 掩码应用（默认关闭）。",
    )
    mask.add_argument(
        "--mask-cmd",
        type=str,
        default=None,
        help=(
            "可选：外部 mask 生成命令。会注入环境变量："
            "FS_INPUT_DIR=输入图片目录，FS_DATA_DIR=data_dir。"
        ),
    )
    mask.add_argument(
        "--sfm-mask-dir",
        type=Path,
        default=DEFAULT_MANUAL_MASK_DIR_REL,
        help="SfM 前应用的掩码目录（与图片同名的 .png/.jpg/.npy）。只对存在 mask 的图片生效。",
    )
    mask.add_argument(
        "--sfm-mask-mode",
        type=str,
        default="keep",
        choices=["erase", "keep"],
        help="erase: mask>0 的像素置黑；keep: 只保留 mask>0 的像素。",
    )
    mask.add_argument(
        "--sfm-mask-output-dir",
        type=Path,
        default=DEFAULT_SFM_MASKED_IMAGES_DIR_REL,
        help="遮罩后图片输出目录（默认 data_dir/_sfm_masked_images）。",
    )

    sfm = parser.add_argument_group("SfM / HLOC (Step 3)")
    sfm.add_argument(
        "--camera-model",
        type=str,
        default="OPENCV",
        choices=[m.name for m in CameraModel],
    )
    sfm.add_argument(
        "--matching-method",
        type=str,
        default="sequential",
        choices=["exhaustive", "sequential", "retrieval"],
    )
    sfm.add_argument("--feature-type", type=str, default="superpoint_aachen")
    sfm.add_argument("--matcher-type", type=str, default="superpoint+lightglue")
    sfm.add_argument(
        "--retrieval-type",
        type=str,
        default="megaloc",
        choices=["netvlad", "megaloc", "dir", "openibl"],
    )
    sfm.add_argument("--num-matched", type=int, default=50)
    sfm.add_argument("--refine-pixsfm", action="store_true")
    sfm.add_argument(
        "--use-single-camera-mode",
        type=_str2bool,
        nargs="?",
        const=True,
        default=True,
    )
    sfm.add_argument("--keep-work-dir", action="store_true")
    sfm.add_argument("--is-panorama", action="store_true")
    sfm.add_argument("--pano-downscale", type=float, default=1.0)

    train = parser.add_argument_group("Step 4 (optional)")
    train_group = train.add_mutually_exclusive_group()
    train_group.add_argument(
        "--train",
        dest="train",
        action="store_true",
        help="启用 Step 4 训练（默认开启）。",
    )
    train_group.add_argument(
        "--no-train",
        dest="train",
        action="store_false",
        help="关闭 Step 4 训练。",
    )
    parser.set_defaults(train=True)
    train.add_argument(
        "--train-cmd",
        type=str,
        default=None,
        help="可选：外部训练命令。会注入环境变量：FS_DATA_DIR=data_dir。",
    )

    return parser


def _apply_sfm_masks_partial(
    *,
    image_dir: Path,
    mask_dir: Path,
    output_dir: Path,
    mode: str,
    overwrite: bool,
) -> Path:
    try:
        import cv2
    except Exception as e:
        raise SystemExit(
            f"Missing dependency for mask application: opencv-python ({type(e).__name__}: {e})"
        )
    try:
        import numpy as np
    except Exception as e:
        raise SystemExit(
            f"Missing dependency for mask application: numpy ({type(e).__name__}: {e})"
        )

    if not image_dir.is_dir():
        raise RuntimeError(f"image_dir is not a directory: {image_dir}")
    if not mask_dir.is_dir():
        raise RuntimeError(f"mask_dir is not a directory: {mask_dir}")

    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Masked image dir exists (use overwrite): {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
    mask_exts = [".png", ".jpg", ".jpeg", ".npy"]

    image_paths = sorted([p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in image_exts])
    if not image_paths:
        raise RuntimeError(f"No images found in {image_dir}")

    def find_mask_path(stem: str) -> Path | None:
        for ext in mask_exts:
            p = mask_dir / f"{stem}{ext}"
            if p.exists():
                return p
        for p in mask_dir.glob(f"{stem}.*"):
            if p.suffix.lower() in set(mask_exts):
                return p
        return None

    for img_path in image_paths:
        mask_path = find_mask_path(img_path.stem)
        if mask_path is None:
            shutil.copy2(img_path, output_dir / img_path.name)
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Cannot read image: {img_path}")
        h, w = img.shape[:2]

        if mask_path.suffix.lower() == ".npy":
            mask = np.load(str(mask_path))
            if mask.ndim >= 3:
                mask = mask[..., 0]
        else:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
            if mask is None:
                raise RuntimeError(f"Cannot read mask: {mask_path}")
            if mask.ndim >= 3:
                mask = mask[..., 0]

        if mask.shape[0] != h or mask.shape[1] != w:
            raise RuntimeError(
                f"Mask resolution mismatch for {img_path.name}: image={w}x{h}, mask={mask.shape[1]}x{mask.shape[0]}"
            )

        m = mask.astype(np.uint8)
        if mode == "erase":
            img[m > 0] = 0
        elif mode == "keep":
            img[m == 0] = 0
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        out_path = output_dir / img_path.name
        cv2.imwrite(str(out_path), img)

    return output_dir


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    stage_to_idx = {"prepare": 0, "extract": 1, "mask": 2, "sfm": 3, "train": 4}
    start_from = str(args.start_from)
    start_idx = stage_to_idx.get(start_from, 0)
    if args.overwrite is None:
        overwrite = start_idx == 0
    else:
        overwrite = bool(args.overwrite)

    # 解析 I/O
    data_dir: Path = args.data_dir.expanduser().resolve()
    log_file_arg: Path = args.log_file.expanduser()
    log_path = (data_dir / log_file_arg).resolve() if not log_file_arg.is_absolute() else log_file_arg.resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    stage_records: list[dict[str, str]] = []
    run_status = "ok"
    run_error: str | None = None
    run_started_at = datetime.datetime.now().isoformat(timespec="seconds")
    pipeline_completed = False

    def _record(stage: str, status: str, duration_s: float | None, detail: str = "") -> None:
        d = "" if duration_s is None else f"{duration_s:.3f}"
        stage_records.append(
            {"stage": str(stage), "status": str(status), "duration_s": d, "detail": str(detail)}
        )

    def _write_log() -> None:
        lines: list[str] = []
        lines.append(f"[{run_started_at}] status={run_status} start_from={start_from} data_dir={data_dir}")
        if run_error:
            lines.append(f"error={run_error}")
        for r in stage_records:
            stage = r["stage"]
            status = r["status"]
            dur = r["duration_s"] or "-"
            detail = r["detail"]
            if detail:
                lines.append(f"{stage}: {status}  {dur}s  {detail}")
            else:
                lines.append(f"{stage}: {status}  {dur}s")
        lines.append("")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines))

    video_arg: Path | None = args.video
    if video_arg is None and args.input_image_dir is None:
        video_arg = DEFAULT_VIDEO_PATH
    video: Path | None = video_arg.expanduser().resolve() if video_arg else None
    input_image_dir: Path | None = (
        args.input_image_dir.expanduser().resolve() if args.input_image_dir else None
    )
    frames_dir: Path | None = (
        args.frames_dir.expanduser().resolve() if args.frames_dir else None
    )

    # 输入只能二选一：video（走 Step 1 抽帧） 或 image_dir（直接用图片）
    if video is not None and input_image_dir is not None:
        raise SystemExit("Only one of --video / --input-image-dir can be provided.")

    if input_image_dir is not None:
        # 直接使用已有图片目录作为 SfM 输入
        if not input_image_dir.is_dir():
            raise SystemExit(f"--input-image-dir is not a directory: {input_image_dir}")
        frames_dir = input_image_dir
        extracted_frames = False
    else:
        # 从视频抽帧到 frames_dir
        assert video is not None
        if not video.is_file():
            raise SystemExit(f"--video does not exist: {video}")
        if frames_dir is None:
            frames_dir = data_dir / "_input_frames"
        extracted_frames = True

    try:
        t0 = time.perf_counter()
        if overwrite or start_idx == 0:
            _prepare_outputs(
                data_dir=data_dir,
                frames_dir=frames_dir if extracted_frames else None,
                overwrite=bool(overwrite),
            )
            _record("prepare", "ok", time.perf_counter() - t0)
        else:
            data_dir.mkdir(parents=True, exist_ok=True)
            if extracted_frames and frames_dir is not None:
                frames_dir.mkdir(parents=True, exist_ok=True)
            _record("prepare", "skipped", None, "reuse existing outputs")

        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

        def _dir_has_images(p: Path) -> bool:
            if not p.is_dir():
                return False
            for f in p.iterdir():
                if f.is_file() and f.suffix.lower() in image_exts:
                    return True
            return False

        if extracted_frames:
            t0 = time.perf_counter()
            if start_idx <= 1:
                _ensure_repo_root_on_syspath()
                from tools.pic_extract.smart_extract import smart_extract_frames

                smart_extract_frames(
                    str(video),
                    str(frames_dir),
                    target_count=int(args.target_frames),
                    blur_threshold=float(args.blur_threshold),
                    min_interval_s=float(args.min_interval_s),
                    max_interval_s=float(args.max_interval_s),
                    resize_max=int(args.resize_max) if args.resize_max is not None else None,
                )
                _record("extract", "ok", time.perf_counter() - t0)
            else:
                if not _dir_has_images(frames_dir):
                    raise SystemExit(
                        f"--start-from {start_from!r} requires existing extracted frames under: {frames_dir}"
                    )
                _record("extract", "skipped", None, f"reuse frames_dir={frames_dir}")
        else:
            _record("extract", "skipped", None, "input is image dir")

        if extracted_frames and start_idx <= 1 and bool(args.pause_after_extract):
            print(f"[main] Frames dir: {frames_dir}", flush=True)
            return 0

        sfm_input_dir = frames_dir
        t0 = time.perf_counter()
        if bool(args.enable_masks):
            sfm_mask_dir_arg: Path = args.sfm_mask_dir.expanduser()
            sfm_mask_dir = (
                (data_dir / sfm_mask_dir_arg).resolve()
                if not sfm_mask_dir_arg.is_absolute()
                else sfm_mask_dir_arg.resolve()
            )
            masked_dir_arg: Path = args.sfm_mask_output_dir.expanduser()
            masked_dir = (
                (data_dir / masked_dir_arg).resolve()
                if not masked_dir_arg.is_absolute()
                else masked_dir_arg.resolve()
            )
            if start_idx <= 2:
                if args.mask_cmd:
                    env = os.environ.copy()
                    env["FS_INPUT_DIR"] = str(frames_dir)
                    env["FS_DATA_DIR"] = str(data_dir)
                    _run_shell(args.mask_cmd, env=env)

                sfm_mask_dir.mkdir(parents=True, exist_ok=True)
                has_any_mask = any(p.is_file() for p in sfm_mask_dir.iterdir())
                if has_any_mask:
                    sfm_input_dir = _apply_sfm_masks_partial(
                        image_dir=frames_dir,
                        mask_dir=sfm_mask_dir,
                        output_dir=masked_dir,
                        mode=str(args.sfm_mask_mode),
                        overwrite=bool(overwrite),
                    )
                    print(f"[main] Using masked images: {sfm_input_dir}", flush=True)
                    _record("mask", "ok", time.perf_counter() - t0, f"masked_dir={masked_dir}")
                else:
                    print(
                        f"[main] Masks enabled but none found, using original images: {sfm_input_dir}",
                        flush=True,
                    )
                    _record("mask", "ok", time.perf_counter() - t0, "enabled but no masks found")
            else:
                if _dir_has_images(masked_dir):
                    sfm_input_dir = masked_dir
                    print(f"[main] Reusing masked images: {sfm_input_dir}", flush=True)
                    _record("mask", "skipped", None, f"reuse masked_dir={masked_dir}")
                else:
                    _record("mask", "skipped", None, "enabled but no masked images to reuse")
        else:
            _record("mask", "skipped", None, "disabled")

        t0 = time.perf_counter()
        if start_idx <= 3:
            _ensure_repo_root_on_syspath()
            _require_modules(
                ["pycolmap", "hloc"],
                hint="Install SfM deps via `pip install -e '.[sfm]' --no-build-isolation` and install Hierarchical-Localization as in tools/sfm/README.md.",
            )
            from tools.sfm.run_hloc_sfm import main as sfm_main

            sfm_argv = [
                "--input-image-dir",
                str(sfm_input_dir),
                "--output-dir",
                str(data_dir),
                "--camera-model",
                str(args.camera_model),
                "--matching-method",
                str(args.matching_method),
                "--feature-type",
                str(args.feature_type),
                "--matcher-type",
                str(args.matcher_type),
                "--retrieval-type",
                str(args.retrieval_type),
                "--num-matched",
                str(int(args.num_matched)),
                "--use-single-camera-mode",
                str(bool(args.use_single_camera_mode)),
            ]
            if bool(overwrite):
                sfm_argv.append("--overwrite")
            if bool(args.keep_work_dir):
                sfm_argv.append("--keep-work-dir")
            if bool(args.refine_pixsfm):
                sfm_argv.append("--refine-pixsfm")
            if bool(args.is_panorama):
                sfm_argv.append("--is-panorama")
                sfm_argv.extend(["--pano-downscale", str(float(args.pano_downscale))])

            print(f"[main] SfM argv: {shlex.join(sfm_argv)}", flush=True)
            sfm_main(sfm_argv)
            _record("sfm", "ok", time.perf_counter() - t0)
        else:
            _record("sfm", "skipped", None, f"start_from={start_from}")

        t0 = time.perf_counter()
        if bool(args.train):
            if start_idx == 4:
                if not (data_dir / "images").is_dir() or not (data_dir / "sparse" / "0").is_dir():
                    raise SystemExit(
                        f"--start-from {start_from!r} requires an existing COLMAP export under: {data_dir}"
                    )
            if args.train_cmd:
                env = os.environ.copy()
                env["FS_DATA_DIR"] = str(data_dir)
                _run_shell(args.train_cmd, env=env)
            else:
                # Step 4: 3DGS 训练（等价于命令行 `fs-train`）
                #
                # 训练入口：friendly_splat.train_app:main（内部使用 tyro.cli 解析 sys.argv）
                #
                # 命令行等价形式（默认值）：
                # fs-train \
                #   --io.data-dir <data_dir> \                       # required：包含 images/ 与 sparse/0
                #   --io.result-dir results \                        # default
                #   --io.device cuda \                               # default
                #   --io.seed 42 \                                   # default
                #   --optim.max-steps 30000 \                        # default
                #   --optim.sh-degree 3 \                            # default
                #   --eval.enable \                                  # 开启评估
                #   --eval.eval-every-n 1 \                          # 每隔N步评估一次（1表示每步都评估）
                #   --eval.compute-lpips                             # 开启LPIPS计算（离线需先下载权重），关闭用 --eval.no-compute-lpips
                #
                # 其他默认值见：friendly_splat/trainer/configs.py
                _ensure_repo_root_on_syspath()
                try:
                    from friendly_splat.train_app import main as train_main
                    from friendly_splat.trainer.configs import IOConfig, TrainConfig
                except Exception as e:
                    raise SystemExit(
                        f"Failed to import training entrypoint ({type(e).__name__}: {e}). "
                        "Install training deps, e.g. `pip install -e '.[train]'`."
                    )

                default_train_cfg = TrainConfig(io=IOConfig(data_dir=str(data_dir)))
                final_train_step = int(default_train_cfg.optim.max_steps)

                train_argv = [
                    "--io.data-dir",
                    str(data_dir),
                    "--io.result-dir",
                    str(data_dir / "results"),
                    "--io.export-splats",
                    "--io.export-format",
                    "ply",
                    "--io.export-steps",
                    str(final_train_step),
                    "--io.save-ckpt",
                    "--io.save-steps",
                    str(final_train_step),
                    "--eval.enable",
                    "--eval.eval-every-n",
                    "500",
                    "--eval.compute-lpips",
                ]
                print(f"[main] 3DGS train argv: {shlex.join(train_argv)}", flush=True)
                prev_argv = sys.argv
                try:
                    sys.argv = ["fs-train", *train_argv]
                    train_main()
                finally:
                    sys.argv = prev_argv
            _record("train", "ok", time.perf_counter() - t0)
        else:
            _record("train", "skipped", None, "disabled")

        print(f"[main] Done. Exported scene: {data_dir}", flush=True)
        pipeline_completed = True
        return 0
    except Exception as e:
        run_status = "failed"
        run_error = f"{type(e).__name__}: {e}"
        raise
    finally:
        if pipeline_completed and run_status == "ok":
            _write_log()


if __name__ == "__main__":
    raise SystemExit(main())
