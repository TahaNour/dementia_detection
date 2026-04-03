"""
Preprocess local videos into sliding-window frame clips for deep learning.

Workflow:
1. Read segment metadata from an Excel workbook with two sheets: D and N.
2. Map rows by order to local class videos in downloaded_videos/dementia and
   downloaded_videos/normotypical.
3. Parse segment strings in the form start-end (seconds or timestamps).
4. Extract clip windows (10 frames, stride 3) and save lossless PNG frames.

Output structure:
    Parent folder: seperated_dataset
    Inside parent: [Type]/[video_id]/[num_segment]/[num_clip]/frame_0001.<ext>

CLI options:
    --excel PATH
        Excel metadata file path.
        Default: segments_visage.xlsx
        Note: if segments_visage.xlsx does not exist, the script tries
        segmants_visage.xlsx automatically.

    --video-dir PATH
        Root video directory containing class subfolders.
        Expected subfolders: dementia/, normotypical/
        Default: downloaded_videos

    --output-dir PATH
        Output root path. The script always writes under a parent folder named
        seperated_dataset. If PATH already ends with seperated_dataset, it is
        used directly; otherwise /seperated_dataset is appended.
        Default: seperated_dataset

    --window-size INT
        Number of frames per clip window.
        Default: 10

    --stride INT
        Sliding-window step in frames.
        Default: 3

    --tail-policy {last10,pad-last}
        last10: create full windows only and force the final full window to
        align with segment end.
        pad-last: keep stride progression and pad beyond segment end by
        repeating the last available frame.
        Default: last10

    --sheet-d NAME
        Sheet name for dementia rows. Name matching is robust and accepts
        aliases (for example D, Dementia, demence).
        Default: D

    --sheet-n NAME
        Sheet name for normotypical rows. Name matching is robust and accepts
        aliases (for example N, Normotypical, control).
        Default: N

    --limit-per-type INT
        Process only first N rows per type for quick testing. 0 means all rows.
        Default: 0

    --verbose
        Print detailed warnings while processing.
        Default: disabled

    --image-format {png,jpg,jpeg}
        Output frame image format.
        Default: png

    --jpeg-quality INT
        JPEG quality in [1, 100], used only when --image-format is jpg/jpeg.
        Default: 92

Example:
    python preprocess_segments_sliding_window.py    d:/dementia_detection/.venv/Scripts/python.exe preprocess_segments_sliding_window.py --output-dir test_output --video-dir test_video --excel test_segment.xlsx    d:/dementia_detection/.venv/Scripts/python.exe preprocess_segments_sliding_window.py --output-dir test_output --video-dir test_video --excel test_segment.xlsx
    python preprocess_segments_sliding_window.py --excel segments_visage.xlsx \
        --video-dir downloaded_videos --output-dir seperated_dataset
    python preprocess_segments_sliding_window.py --image-format jpg --jpeg-quality 92
    python preprocess_segments_sliding_window.py --sheet-d Feuil1 --sheet-n Feuil1 \
        --limit-per-type 1 --verbose
"""

from __future__ import annotations

import argparse
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import pandas as pd
from tqdm import tqdm


SEGMENT_SPLIT_RE = re.compile(r"\s*[\-\u2013\u2014]\s*")
ROW_TOKEN_RE = re.compile(r"row(\d+)", re.IGNORECASE)
FORMAT_TOKEN_RE = re.compile(r"\.f(\d+)$", re.IGNORECASE)


@dataclass
class FailureRecord:
    type_label: str
    video_id: str
    video_path: str
    segment_index: str
    segment_value: str
    reason: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract sliding-window frame clips from segmented videos."
    )
    parser.add_argument(
        "--excel",
        default="segments_visage.xlsx",
        help="Path to metadata workbook (supports fallback to segmants_visage.xlsx).",
    )
    parser.add_argument(
        "--video-dir",
        default="downloaded_videos",
        help="Root directory containing dementia/ and normotypical/ subfolders.",
    )
    parser.add_argument(
        "--output-dir",
        default="seperated_dataset",
        help="Output root directory.",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=10,
        help="Number of frames per clip.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=3,
        help="Stride between consecutive clips.",
    )
    parser.add_argument(
        "--tail-policy",
        choices=["last10", "pad-last"],
        default="last10",
        help=(
            "last10: force final clip to be the segment's last full 10-frame window; "
            "pad-last: allow tail clips and pad with last frame."
        ),
    )
    parser.add_argument(
        "--sheet-d",
        default="D",
        help="Sheet name for dementia rows.",
    )
    parser.add_argument(
        "--sheet-n",
        default="N",
        help="Sheet name for normotypical rows.",
    )
    parser.add_argument(
        "--limit-per-type",
        type=int,
        default=0,
        help="Optional debug limit of rows to process per type (0 = all).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed warnings during processing.",
    )
    parser.add_argument(
        "--image-format",
        choices=["png", "jpg", "jpeg"],
        default="png",
        help="Output frame format.",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=92,
        help="JPEG quality (1-100) used when --image-format is jpg/jpeg.",
    )
    return parser.parse_args()


def resolve_excel_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.exists():
        return path

    # Backward-compatible typo fallback used in the initial requirement.
    if path.name == "segments_visage.xlsx":
        fallback = path.with_name("segmants_visage.xlsx")
        if fallback.exists():
            return fallback

    raise FileNotFoundError(f"Excel metadata file not found: {path}")


def to_seconds(token: str) -> float:
    token = token.strip()
    if not token:
        raise ValueError("empty time token")

    if ":" not in token:
        return float(token)

    parts = token.split(":")
    if len(parts) > 3:
        raise ValueError(f"invalid timestamp format: {token}")

    value = 0.0
    for part in parts:
        value = value * 60.0 + float(part)
    return value


def parse_segment(segment_text: str) -> Tuple[float, float]:
    normalized = str(segment_text).strip()
    if not normalized:
        raise ValueError("empty segment")

    pieces = SEGMENT_SPLIT_RE.split(normalized, maxsplit=1)
    if len(pieces) != 2:
        raise ValueError(f"invalid segment format: {segment_text}")

    start = to_seconds(pieces[0])
    end = to_seconds(pieces[1])

    if end <= start:
        raise ValueError(f"segment end <= start: {segment_text}")

    return start, end


def sanitize_name(value: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value).strip())
    cleaned = cleaned.strip("._")
    return cleaned or fallback


def pick_best_mp4(paths: Iterable[Path]) -> Path:
    candidates = list(paths)
    if not candidates:
        raise ValueError("no candidate paths")

    def rank(path: Path) -> Tuple[int, int, str]:
        stem = path.stem
        fmt_match = FORMAT_TOKEN_RE.search(stem)
        if fmt_match:
            fmt_num = int(fmt_match.group(1))
            return (0, fmt_num, path.name)
        return (1, -1, path.name)

    return sorted(candidates, key=rank, reverse=True)[0]


def build_ordered_video_list(class_dir: Path) -> List[Path]:
    if not class_dir.exists():
        return []

    grouped: Dict[int, List[Path]] = {}
    for path in class_dir.glob("*.mp4"):
        token = ROW_TOKEN_RE.search(path.stem)
        if token is None:
            continue
        row_num = int(token.group(1))
        grouped.setdefault(row_num, []).append(path)

    ordered_rows = sorted(grouped)
    selected = [pick_best_mp4(grouped[row]) for row in ordered_rows]
    return selected


def get_clip_starts(
    start_frame: int,
    end_frame: int,
    window_size: int,
    stride: int,
    tail_policy: str,
) -> List[int]:
    segment_len = end_frame - start_frame + 1
    if segment_len < window_size:
        return []

    starts: List[int] = []
    if tail_policy == "pad-last":
        s = start_frame
        while s <= end_frame:
            starts.append(s)
            s += stride
        return starts

    # Default behavior: only full windows, then force the final window to end exactly
    # on the segment's last frame if not already covered.
    max_full_start = end_frame - window_size + 1
    s = start_frame
    while s <= max_full_start:
        starts.append(s)
        s += stride

    if not starts:
        starts.append(max_full_start)
    elif starts[-1] != max_full_start:
        starts.append(max_full_start)

    # De-duplicate in case stride already landed exactly on max_full_start.
    return sorted(set(starts))


def frame_indices_for_clip(
    clip_start: int,
    end_frame: int,
    window_size: int,
    tail_policy: str,
) -> List[int]:
    indices = [clip_start + i for i in range(window_size)]
    if tail_policy == "pad-last":
        return [min(i, end_frame) for i in indices]
    return indices


def read_frame_with_fallback(
    cap: cv2.VideoCapture,
    frame_index: int,
    min_index: int,
    max_index: int,
    frame_cache: Dict[int, any],
) -> Optional[any]:
    if frame_index in frame_cache:
        return frame_cache[frame_index]

    def try_read(idx: int) -> Optional[any]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok and frame is not None:
            frame_cache[idx] = frame
            return frame
        return None

    frame = try_read(frame_index)
    if frame is not None:
        return frame

    max_distance = max(frame_index - min_index, max_index - frame_index)
    for offset in range(1, max_distance + 1):
        left = frame_index - offset
        right = frame_index + offset

        if left >= min_index:
            frame = try_read(left)
            if frame is not None:
                return frame

        if right <= max_index:
            frame = try_read(right)
            if frame is not None:
                return frame

    return None


def _canonical_sheet_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


def resolve_sheet_name(
    workbook: Dict[str, pd.DataFrame], requested: str, type_label: str
) -> str:
    if requested in workbook:
        return requested

    key_to_actual = {_canonical_sheet_key(k): k for k in workbook.keys()}
    req_key = _canonical_sheet_key(requested)
    if req_key in key_to_actual:
        return key_to_actual[req_key]

    if type_label == "D":
        aliases = ["d", "dementia", "demence", "dem"]
    else:
        aliases = ["n", "normotypical", "normal", "control", "normo"]

    for alias in aliases:
        alias_key = _canonical_sheet_key(alias)
        if alias_key in key_to_actual:
            return key_to_actual[alias_key]

    raise ValueError(
        f"Could not resolve sheet for type '{type_label}'. Available sheets: {list(workbook.keys())}"
    )


def save_failure_log(records: List[FailureRecord], output_dir: Path) -> Optional[Path]:
    if not records:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "failed_items.csv"
    rows = [
        {
            "type": r.type_label,
            "video_id": r.video_id,
            "video_path": r.video_path,
            "segment_index": r.segment_index,
            "segment_value": r.segment_value,
            "reason": r.reason,
        }
        for r in records
    ]
    pd.DataFrame(rows).to_csv(log_path, index=False, encoding="utf-8")
    return log_path


def process_video_row(
    *,
    type_label: str,
    video_path: Path,
    video_id: str,
    segment_values: List[str],
    output_root: Path,
    window_size: int,
    stride: int,
    tail_policy: str,
    image_format: str,
    jpeg_quality: int,
    verbose: bool,
    failures: List[FailureRecord],
) -> Tuple[int, int, int]:
    clips_saved = 0
    clips_skipped = 0
    frame_failures = 0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        failures.append(
            FailureRecord(type_label, video_id, str(video_path), "-", "-", "video_open_failed")
        )
        return clips_saved, clips_skipped, frame_failures

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if not fps or fps <= 0 or total_frames <= 0:
            failures.append(
                FailureRecord(
                    type_label,
                    video_id,
                    str(video_path),
                    "-",
                    "-",
                    "invalid_video_metadata",
                )
            )
            return clips_saved, clips_skipped, frame_failures

        for seg_idx, seg_raw in enumerate(segment_values, start=1):
            seg_text = str(seg_raw).strip()
            seg_dir = output_root / type_label / video_id / f"{seg_idx:03d}"

            try:
                start_sec, end_sec = parse_segment(seg_text)
            except Exception as exc:
                failures.append(
                    FailureRecord(
                        type_label,
                        video_id,
                        str(video_path),
                        str(seg_idx),
                        seg_text,
                        f"segment_parse_error:{exc}",
                    )
                )
                if verbose:
                    print(f"[WARN] {type_label}/{video_id} segment {seg_idx}: {exc}")
                continue

            start_frame = max(0, int(math.floor(start_sec * fps)))
            end_frame = min(total_frames - 1, int(math.ceil(end_sec * fps)) - 1)

            if end_frame < start_frame:
                failures.append(
                    FailureRecord(
                        type_label,
                        video_id,
                        str(video_path),
                        str(seg_idx),
                        seg_text,
                        "empty_segment_after_clamp",
                    )
                )
                continue

            if end_frame - start_frame + 1 < window_size:
                failures.append(
                    FailureRecord(
                        type_label,
                        video_id,
                        str(video_path),
                        str(seg_idx),
                        seg_text,
                        "segment_shorter_than_window",
                    )
                )
                continue

            clip_starts = get_clip_starts(start_frame, end_frame, window_size, stride, tail_policy)
            if not clip_starts:
                failures.append(
                    FailureRecord(
                        type_label,
                        video_id,
                        str(video_path),
                        str(seg_idx),
                        seg_text,
                        "no_clips_generated",
                    )
                )
                continue

            frame_cache: Dict[int, any] = {}
            clip_bar = tqdm(
                clip_starts,
                desc=f"{type_label}/{video_id}/seg{seg_idx:03d}",
                leave=False,
            )

            for clip_idx, clip_start in enumerate(clip_bar, start=1):
                clip_dir = seg_dir / f"{clip_idx:04d}"
                clip_dir.mkdir(parents=True, exist_ok=True)

                indices = frame_indices_for_clip(clip_start, end_frame, window_size, tail_policy)
                clip_ok = True

                for frame_pos, frame_index in enumerate(indices, start=1):
                    frame = read_frame_with_fallback(
                        cap,
                        frame_index,
                        start_frame,
                        end_frame,
                        frame_cache,
                    )
                    if frame is None:
                        clip_ok = False
                        frame_failures += 1
                        failures.append(
                            FailureRecord(
                                type_label,
                                video_id,
                                str(video_path),
                                str(seg_idx),
                                seg_text,
                                f"frame_unreadable_at_{frame_index}",
                            )
                        )
                        break

                    frame_ext = "jpg" if image_format == "jpeg" else image_format
                    frame_path = clip_dir / f"frame_{frame_pos:04d}.{frame_ext}"
                    if frame_ext == "jpg":
                        ok = cv2.imwrite(
                            str(frame_path),
                            frame,
                            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
                        )
                    else:
                        ok = cv2.imwrite(str(frame_path), frame)
                    if not ok:
                        clip_ok = False
                        frame_failures += 1
                        failures.append(
                            FailureRecord(
                                type_label,
                                video_id,
                                str(video_path),
                                str(seg_idx),
                                seg_text,
                                f"frame_write_failed_{frame_path.name}",
                            )
                        )
                        break

                if clip_ok:
                    clips_saved += 1
                else:
                    clips_skipped += 1

    finally:
        cap.release()

    return clips_saved, clips_skipped, frame_failures


def main() -> None:
    args = parse_args()

    excel_path = resolve_excel_path(args.excel)
    video_root = Path(args.video_dir)
    output_root = Path(args.output_dir)
    if output_root.name.lower() != "seperated_dataset":
        output_root = output_root / "seperated_dataset"
    output_root.mkdir(parents=True, exist_ok=True)

    if not video_root.exists():
        raise FileNotFoundError(f"Video directory not found: {video_root}")

    if args.window_size <= 0:
        raise ValueError("window-size must be > 0")
    if args.stride <= 0:
        raise ValueError("stride must be > 0")
    if not (1 <= args.jpeg_quality <= 100):
        raise ValueError("jpeg-quality must be in [1, 100]")

    class_to_folder = {
        "D": "dementia",
        "N": "normotypical",
    }

    sheet_map = {
        "D": args.sheet_d,
        "N": args.sheet_n,
    }

    ordered_videos: Dict[str, List[Path]] = {}
    for type_label, folder_name in class_to_folder.items():
        videos = build_ordered_video_list(video_root / folder_name)
        ordered_videos[type_label] = videos
        print(f"[*] {type_label}: found {len(videos)} mapped .mp4 videos in {folder_name}")

    workbook = pd.read_excel(excel_path, sheet_name=None, engine="openpyxl", dtype=str)

    for t, sheet_name in list(sheet_map.items()):
        sheet_map[t] = resolve_sheet_name(workbook, sheet_name, t)

    failures: List[FailureRecord] = []
    total_saved = 0
    total_skipped = 0
    total_frame_failures = 0
    total_rows = 0

    rows_to_process: List[Tuple[str, int, str, List[str], Path]] = []

    for type_label, sheet_name in sheet_map.items():
        df = workbook[sheet_name]
        if df.empty:
            print(f"[WARN] Sheet {sheet_name} is empty")
            continue

        available_videos = ordered_videos[type_label]

        # First column is ID, all remaining columns are segment candidates.
        for row_idx in range(len(df)):
            if args.limit_per_type and row_idx >= args.limit_per_type:
                break

            row = df.iloc[row_idx]
            video_id_raw = row.iloc[0] if len(row) > 0 else ""
            video_id = sanitize_name(str(video_id_raw), f"{type_label}_row_{row_idx + 1:04d}")

            segment_values: List[str] = []
            for cell in row.iloc[1:]:
                if pd.isna(cell):
                    continue
                cell_text = str(cell).strip()
                if cell_text:
                    segment_values.append(cell_text)

            if not segment_values:
                failures.append(
                    FailureRecord(type_label, video_id, "", "-", "", "no_segments_in_row")
                )
                continue

            if row_idx >= len(available_videos):
                failures.append(
                    FailureRecord(
                        type_label,
                        video_id,
                        "",
                        "-",
                        "",
                        "row_has_no_matching_local_video",
                    )
                )
                continue

            rows_to_process.append(
                (type_label, row_idx, video_id, segment_values, available_videos[row_idx])
            )

    total_rows = len(rows_to_process)
    print(f"[*] Processing {total_rows} rows from workbook: {excel_path}")

    row_bar = tqdm(rows_to_process, desc="Videos", unit="video")
    for type_label, row_idx, video_id, segment_values, video_path in row_bar:
        row_bar.set_postfix_str(f"{type_label} row={row_idx + 1} id={video_id}")

        try:
            saved, skipped, frame_fails = process_video_row(
                type_label=type_label,
                video_path=video_path,
                video_id=video_id,
                segment_values=segment_values,
                output_root=output_root,
                window_size=args.window_size,
                stride=args.stride,
                tail_policy=args.tail_policy,
                image_format=args.image_format,
                jpeg_quality=args.jpeg_quality,
                verbose=args.verbose,
                failures=failures,
            )
        except Exception as exc:
            failures.append(
                FailureRecord(
                    type_label,
                    video_id,
                    str(video_path),
                    "-",
                    "-",
                    f"video_processing_exception:{exc}",
                )
            )
            continue

        total_saved += saved
        total_skipped += skipped
        total_frame_failures += frame_fails

    fail_log_path = save_failure_log(failures, output_root)

    print("\n" + "=" * 72)
    print("Processing complete")
    print(f"Rows processed:      {total_rows}")
    print(f"Clips saved:         {total_saved}")
    print(f"Clips skipped:       {total_skipped}")
    print(f"Frame failures:      {total_frame_failures}")
    print(f"Failure records:     {len(failures)}")
    if fail_log_path is not None:
        print(f"Failure log:         {fail_log_path}")


if __name__ == "__main__":
    main()
