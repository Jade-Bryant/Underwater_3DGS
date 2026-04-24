from __future__ import annotations

r"""
FriendlySplat 一键流程入口（按你最初 main.py 的 Step 0~4 注释补全）。

Step 0: 重建前准备（可选清理旧输出）
Step 1: 从视频抽帧（可选；也支持直接给图片目录）
Step 2: HLOC 特征提取/匹配 + SfM 稀疏重建，导出 COLMAP 场景到 data_dir/
Step 3: （可选）训练（默认开启）+ 评估（默认开启）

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
    --resize-max 1600 \                                      # 默认 1600
    --stereo-side both                                       # 双目拆分: both/left/right/none（默认 both）

Step 2 SfM（等价于调用 fs-sfm）：
  fs-sfm \
    --input-image-dir <frames_dir> \                         # frames_dir
    --output-dir <data_dir> \                                # SfM 输出目录
    --camera-model OPENCV \                                  # 默认 OPENCV
    --matching-method sequential \                           # 默认 sequential
    --feature-type superpoint_aachen \                       # 默认 superpoint_aachen
    --matcher-type superpoint+lightglue \                    # 默认 superpoint+lightglue
    --retrieval-type megaloc \                               # 默认 megaloc
    --num-matched 50 \                                       # 默认 50
    --use-single-camera-mode True                            # 默认 True

Step 3 3DGS 训练 + 评估（等价于调用 fs-train，默认开启，可用 --no-train 关闭）：
  fs-train \
    --io.data-dir <data_dir> \                               # required：包含 images/ 与 sparse/0
    --io.result-dir results \                                # 默认 results
    --optim.max-steps 15000 \                                # 默认 15000
    --hard_prune.enable \                                    # 开启硬剪枝（12001步后开始）
    --hard_prune.start-step 12001 \                          # 从 12001 步开始剪枝
    --strategy.refine-stop-iter 10000                        # densification 在 10000 步停止

典型用法：
  python main.py --video /path/to.mp4 --data-dir /path/to/data --camera-model OPENCV
  python main.py --video /path/to.mp4 --data-dir /path/to/data --stereo-side left   # 仅左相机
  python main.py --input-image-dir /path/to/frames --data-dir /path/to/data --camera-model OPENCV

默认会清理上次图片/重建缓存；如需保留，添加 --no-overwrite。

训练指令：python main.py
如果训练完成后需要查看结果，直接命令行输入 fs-view --result-dir ./workspace/data/results 即可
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

DEFAULT_VIDEO_PATH = Path("./workspace/data/video/zhiyuan1.webm")
DEFAULT_DATA_DIR = Path("./workspace/data")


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
        # 清理 SfM 的输出与中间文件
        for rel in ("sparse", "_sfm_work", "stereo"):
            _safe_rmtree(data_dir / rel)
        # 清理所有图片目录（images, images_2, images_4 等）
        for p in data_dir.glob("images*"):
            if p.is_dir():
                _safe_rmtree(p)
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
        description="FriendlySplat end-to-end pipeline: (optional) video -> frames -> SfM."
    )

    pipeline = parser.add_argument_group("Pipeline")
    pipeline.add_argument(
        "--start-from",
        type=str,
        default="prepare",
        choices=["prepare", "extract", "sfm", "train"],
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
    io.add_argument(
        "--data-downscale",
        type=float,
        default=2.0,
        help="3DGS 训练时的图片缩放倍数（1.0表示原图；2.0表示宽/高各减半，显存减为1/4）。建议 8GB 显存设为 2.0 或更高。",
    )
    io.add_argument(
        "--train-steps",
        type=int,
        default=15000,
        help="3DGS 训练的总迭代步数（默认 15000）。步数越多质量通常越好，但耗时更长。",
    )
    io.add_argument(
        "--max-gaussians",
        type=int,
        default=500000,
        help="限制高斯球的最大数量（默认 500,000）。降低此值可以显著减少显存占用并提升训练速度，但可能损失细节。",
    )
    parser.set_defaults(overwrite=None)

    extract = parser.add_argument_group("Frame Extraction (Step 1)")
    extract.add_argument("--target-frames", type=int, default=100)
    extract.add_argument("--blur-threshold", type=float, default=30.0)
    extract.add_argument("--min-interval-s", type=float, default=0.5)
    extract.add_argument("--max-interval-s", type=float, default=2.0)
    extract.add_argument("--resize-max", type=int, default=1600)
    extract.add_argument(
        "--stereo-side",
        type=str,
        default="left",
        choices=["none", "left", "right", "both"],
        help=(
            "双目视频拆分模式（视频左半=左相机，右半=右相机）："
            " 'left' 仅保存左相机；'right' 仅保存右相机；"
            " 'both' 同时保存左右两路（默认）；'none' 不裁切。"
        ),
    )
    extract.add_argument(
        "--pause-after-extract",
        action="store_true",
        help="抽帧完成后直接退出，便于你用本地 GUI 手工查看。",
    )

    sfm = parser.add_argument_group("SfM / HLOC (Step 2)")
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


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    stage_to_idx = {"prepare": 0, "extract": 1, "sfm": 2, "train": 3}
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
                    resize_max=int(args.resize_max),
                    stereo_side=str(args.stereo_side),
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
        if start_idx <= 2:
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
            if start_idx == 3:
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
                except Exception as e:
                    raise SystemExit(
                        f"Failed to import training entrypoint ({type(e).__name__}: {e}). "
                        "Install training deps, e.g. `pip install -e '.[train]'`."
                    )

                final_train_step = int(args.train_steps)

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
                    "--optim.max-steps",
                    str(final_train_step),
                    "--data.data-factor",
                    str(float(args.data_downscale)),
                    "--strategy.densification-budget",
                    str(int(args.max_gaussians)),
                    "--strategy.mcmc-cap-max",
                    str(int(args.max_gaussians)),
                    "--strategy.refine-stop-iter",
                    "10000",
                    "--gns.final-budget",
                    str(int(args.max_gaussians)),
                    "--hard_prune.enable",
                    "--hard_prune.start-step",
                    "12001",
                    "--hard_prune.stop-step",
                    str(final_train_step),
                    "--hard_prune.final-budget",
                    str(int(args.max_gaussians)),
                    "--eval.no-enable",
                    "--viewer.disable-viewer",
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

        desktop = Path("/mnt/c/Users/15248/Desktop")
        if desktop.is_dir():
            ply_files = sorted((data_dir / "results").rglob("*.ply"))
            if ply_files:
                for ply in ply_files:
                    dest = desktop / ply.name
                    shutil.copy2(ply, dest)
                    print(f"[main] Copied {ply.name} -> {dest}", flush=True)
            else:
                print("[main] No .ply files found to copy to Desktop.", flush=True)
        else:
            print(f"[main] Desktop not found, skipping copy: {desktop}", flush=True)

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
