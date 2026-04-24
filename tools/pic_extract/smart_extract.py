import cv2
import sys
import os
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

def variance_of_laplacian(image):
    """
    计算图像的拉普拉斯方差，用于评估模糊程度。
    值越小越模糊。
    """
    return cv2.Laplacian(image, cv2.CV_64F).var()

def _resize_max_side(frame, resize_max):
    if resize_max is None:
        return frame
    h, w = frame.shape[:2]
    m = max(h, w)
    if m <= resize_max:
        return frame
    scale = resize_max / float(m)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

def _crop_stereo_side(frame, side: str):
    """从左右并排双目帧中裁取指定半边。side: 'left' | 'right'"""
    h, w = frame.shape[:2]
    if side == "left":
        return frame[:, : w // 2]
    return frame[:, w // 2 :]


def smart_extract_frames(
    video_path,
    output_dir,
    target_count=80,
    blur_threshold=30.0,
    min_interval_s=0.5,
    max_interval_s=2.0,
    resize_max=1600,
    stereo_side="both",
):
    """
    智能抽帧算法（支持左右并排双目视频）：
    1. 扫描整个视频，计算每一帧的清晰度得分（Laplacian方差）。
    2. 将视频划分为 target_count 个时间段。
    3. 在每个时间段内，选择得分最高的帧作为候选帧。
    4. 如果某段内所有帧都低于 blur_threshold，则仍然选择其中最好的，但会打印警告。
    5. 保存最终选出的帧。

    stereo_side: 'left'  仅保存左相机（左半帧）
                 'right' 仅保存右相机（右半帧）
                 'both'  同时保存左右两路（frame_XXXX_L.jpg / frame_XXXX_R.jpg）
                 'none'  不做裁切，直接保存原始帧
    """
    if not os.path.exists(video_path):
        print(f"[错误] 视频文件不存在: {video_path}")
        sys.exit(1)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 清空现有图片
    print(f"[信息] 正在清空输出目录: {output_dir}")
    for f in output_dir.glob("*.jpg"):
        try:
            f.unlink()
        except:
            pass

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[错误] 无法打开视频: {video_path}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # 强制修正帧率为 10 FPS (针对读错的情况)
    if fps > 30 or fps <= 0:
        print(f"[警告] 读取到的 FPS 为 {fps}，强制修正为 10.0 FPS")
        fps = 10.0
    
    # Fallback for webm or other formats where total_frames might not be readable
    if total_frames <= 0:
        print("[警告] 无法通过 CAP_PROP_FRAME_COUNT 获取总帧数，尝试逐帧计算...")
        # 逐帧读取来计算总数
        total_frames = 0
        while True:
            ret = cap.grab()
            if not ret:
                break
            total_frames += 1
        # 重新打开以重置位置
        cap.release()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[错误] 无法重新打开视频: {video_path}")
            sys.exit(1)

    duration = total_frames / fps if fps > 0 else 0
    
    print(f"[信息] 视频信息: {total_frames} 帧, {fps:.2f} FPS, 时长 {duration:.2f}s")

    # 当 both 模式时，每个视频帧产生 L+R 两张图，所以实际选帧数减半
    select_count = (target_count // 2) if stereo_side == "both" else target_count
    print(
        f"[信息] 目标图片数: {target_count}"
        + (f"（双目模式，选 {select_count} 帧 × 2 路）" if stereo_side == "both" else "")
        + "，开始智能扫描..."
    )
    print(f"[信息] 时间间隔约束: {min_interval_s:.2f}s ~ {max_interval_s:.2f}s")
    if resize_max is not None:
        print(f"[信息] 输出与打分 resize_max: {resize_max}")

    if fps <= 0 or total_frames <= 0:
        print("[错误] 无法读取视频帧率或总帧数。")
        sys.exit(1)

    if min_interval_s <= 0 or max_interval_s <= 0 or min_interval_s > max_interval_s:
        print("[错误] 时间间隔参数非法。")
        sys.exit(1)

    min_count = int(np.ceil(duration / max_interval_s)) + 1 if duration > 0 else 1
    max_count = int(np.floor(duration / min_interval_s)) + 1 if duration > 0 else 1
    if select_count < min_count or select_count > max_count:
        print(
            f"[错误] 目标帧数 {select_count} 在当前视频时长下无法满足间隔约束。"
            f"可行范围约为 [{min_count}, {max_count}]。"
        )
        sys.exit(1)

    # 用左半帧（或原始帧）计算清晰度得分，保证左右两路选帧一致
    _score_side = "left" if stereo_side in ("left", "both") else ("right" if stereo_side == "right" else "none")

    # 第一步：计算所有帧的得分
    # 为了节省内存和时间，我们不保存所有帧的图像，只保存 (frame_idx, score)
    # 如果视频非常长，可以考虑每隔几帧采样一次，这里我们逐帧扫描以获得最佳结果
    frame_scores = []

    pbar = tqdm(total=total_frames, desc="扫描帧质量", unit="frame")

    curr_frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        score_frame = _crop_stereo_side(frame, _score_side) if _score_side != "none" else frame

        # 转为灰度图计算清晰度
        frame_s = _resize_max_side(score_frame, resize_max)
        gray = cv2.cvtColor(frame_s, cv2.COLOR_BGR2GRAY)
        score = cv2.Laplacian(gray, cv2.CV_64F).var()
        frame_scores.append(score)

        curr_frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()

    if len(frame_scores) < select_count:
        print(f"[警告] 视频总帧数 ({len(frame_scores)}) 小于选帧数 ({select_count})，将使用所有帧。")
        select_count = len(frame_scores)

    # 第二步：划分时间段并选择最佳帧
    segment_size = len(frame_scores) / select_count
    selected_indices = []

    print(f"[信息] 正在筛选最佳帧...")
    min_gap = max(1, int(round(min_interval_s * fps)))
    max_gap = max(min_gap, int(round(max_interval_s * fps)))
    prev_idx = None

    for i in range(select_count):
        start_idx = int(i * segment_size)
        end_idx = int((i + 1) * segment_size)
        
        # 确保不越界
        end_idx = min(end_idx, len(frame_scores))
        if start_idx >= end_idx:
            continue
            
        search_lo = start_idx
        search_hi = end_idx
        if prev_idx is not None:
            search_lo = max(search_lo, prev_idx + min_gap)
            search_hi = min(search_hi, prev_idx + max_gap + 1)

        if search_lo >= search_hi:
            if prev_idx is None:
                print("[错误] 区间范围计算错误。")
                sys.exit(1)
            search_lo = prev_idx + min_gap
            search_hi = min(len(frame_scores), prev_idx + max_gap + 1)

        if search_lo >= search_hi:
            print(f"[错误] 无法在第 {i+1} 个区间内找到满足时间间隔约束的帧。")
            sys.exit(1)

        scores_slice = np.array(frame_scores[search_lo:search_hi], dtype=np.float64)
        valid_mask = scores_slice >= float(blur_threshold)
        if np.any(valid_mask):
            valid_scores = scores_slice.copy()
            valid_scores[~valid_mask] = -np.inf
            rel_idx = int(np.argmax(valid_scores))
        else:
            rel_idx = int(np.argmax(scores_slice))
            best_score = float(scores_slice[rel_idx])
            print(f"[警告] 第 {i+1} 个区间未找到高于阈值的帧，使用最清晰帧 (score={best_score:.2f})。")

        best_absolute_idx = search_lo + rel_idx
        selected_indices.append(best_absolute_idx)
        prev_idx = best_absolute_idx
 
    if len(selected_indices) >= 2:
        gaps_s = np.diff(np.array(selected_indices, dtype=np.float64)) / float(fps)
        print(f"[信息] 实际相邻时间间隔统计: min={gaps_s.min():.3f}s, max={gaps_s.max():.3f}s, mean={gaps_s.mean():.3f}s")

    # 第三步：重新打开视频，保存选中的帧
    print(f"[信息] 正在保存 {len(selected_indices)} 张优选关键帧...")
    if stereo_side == "both":
        print(f"[信息] 双目模式：每帧拆分为左右两路，共保存 {len(selected_indices) * 2} 张图片")

    cap = cv2.VideoCapture(str(video_path))
    saved_count = 0

    # 优化：将选中的索引排序，以便按顺序读取
    selected_indices.sort()

    # 使用集合来快速查找
    indices_set = set(selected_indices)

    current_read_idx = 0
    # pbar = tqdm(total=len(selected_indices), desc="保存关键帧", unit="img")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if current_read_idx in indices_set:
            if stereo_side == "both":
                left_frame = _resize_max_side(_crop_stereo_side(frame, "left"), resize_max)
                right_frame = _resize_max_side(_crop_stereo_side(frame, "right"), resize_max)
                cv2.imwrite(str(output_dir / f"frame_{saved_count + 1:04d}_L.jpg"), left_frame)
                cv2.imwrite(str(output_dir / f"frame_{saved_count + 1:04d}_R.jpg"), right_frame)
            elif stereo_side in ("left", "right"):
                cropped = _resize_max_side(_crop_stereo_side(frame, stereo_side), resize_max)
                cv2.imwrite(str(output_dir / f"frame_{saved_count + 1:04d}.jpg"), cropped)
            else:
                frame_out = _resize_max_side(frame, resize_max)
                cv2.imwrite(str(output_dir / f"frame_{saved_count + 1:04d}.jpg"), frame_out)
            saved_count += 1
            # pbar.update(1)

        current_read_idx += 1

        # 如果已经保存完了，提前退出
        if saved_count >= len(selected_indices):
            break

    # pbar.close()
    cap.release()
    total_saved = saved_count * 2 if stereo_side == "both" else saved_count
    print(f"[完成] 智能抽帧结束，共保存 {total_saved} 张图片到 {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart Frame Extraction using Laplacian Variance")
    parser.add_argument("--video", type=str, required=True, help="Path to video file")
    parser.add_argument("--output", type=str, required=True, help="Output directory for frames")
    parser.add_argument("--target", type=int, default=80, help="Target number of frames to extract")
    parser.add_argument("--blur-threshold", type=float, default=30.0, help="Laplacian variance threshold")
    parser.add_argument("--min-interval", type=float, default=0.5, help="Min time interval between frames (s)")
    parser.add_argument("--max-interval", type=float, default=2.0, help="Max time interval between frames (s)")
    parser.add_argument("--resize-max", type=int, default=1600, help="Resize max side length for scoring and output")
    parser.add_argument(
        "--stereo-side",
        type=str,
        default="both",
        choices=["none", "left", "right", "both"],
        help="Stereo split mode: 'left'=left camera only, 'right'=right camera only, 'both'=save both (default), 'none'=no split",
    )
    args = parser.parse_args()

    smart_extract_frames(
        args.video,
        args.output,
        target_count=args.target,
        blur_threshold=args.blur_threshold,
        min_interval_s=args.min_interval,
        max_interval_s=args.max_interval,
        resize_max=args.resize_max,
        stereo_side=args.stereo_side,
    )
