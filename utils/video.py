from pathlib import Path

import cv2
import numpy as np
from tqdm.auto import tqdm

from config import ProjectConfig
from utils.files import clear_matching_files, get_first_video


def get_video_info(video_path: Path) -> dict[str, float | int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    return {
        "frame_count": frame_count,
        "fps": fps,
        "width": width,
        "height": height,
        "duration_seconds": frame_count / fps if fps > 0 else 0,
    }


def extract_clean_frames(config: ProjectConfig) -> dict[str, float | int]:
    video_path = get_first_video(config.raw_dir)
    info = get_video_info(video_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    clear_matching_files(config.clean_frames_dir, "frame_*.png")

    saved_count = 0
    frame_index = 0
    for _ in tqdm(range(int(info["frame_count"])), desc="Extracting and resizing frames"):
        success, frame_bgr = cap.read()
        if not success:
            break

        if frame_index % config.frame_stride == 0:
            resized_frame = cv2.resize(
                frame_bgr,
                (config.target_width, config.target_height),
                interpolation=cv2.INTER_AREA,
            )
            output_path = config.clean_frames_dir / f"frame_{saved_count:05d}.png"
            if not cv2.imwrite(str(output_path), resized_frame):
                raise RuntimeError(f"Could not save: {output_path}")
            saved_count += 1

        frame_index += 1

    cap.release()
    return {**info, "saved_count": saved_count}


def add_gaussian_noise(config: ProjectConfig) -> int:
    rng = np.random.default_rng(config.random_seed)
    clear_matching_files(config.noisy_frames_dir, "frame_*.png")

    clean_frame_paths = sorted(config.clean_frames_dir.glob("frame_*.png"))
    if not clean_frame_paths:
        raise RuntimeError(f"No clean frames found in: {config.clean_frames_dir}")

    saved_count = 0
    for clean_path in tqdm(clean_frame_paths, desc="Adding noise"):
        clean_frame = cv2.imread(str(clean_path))
        if clean_frame is None:
            raise RuntimeError(f"Could not read clean frame: {clean_path}")

        clean_float_frame = clean_frame.astype(np.float32)
        gaussian_noise = rng.normal(
            loc=0.0,
            scale=config.noise_std,
            size=clean_float_frame.shape,
        )
        noisy_float_frame = clean_float_frame + gaussian_noise
        noisy_bgr = np.clip(noisy_float_frame, 0, 255).astype(np.uint8)
        output_path = config.noisy_frames_dir / clean_path.name

        if not cv2.imwrite(str(output_path), noisy_bgr):
            raise RuntimeError(f"Could not save noisy frame: {output_path}")
        saved_count += 1

    return saved_count


def frames_to_video(frame_dir: Path, output_path: Path, fps: float) -> Path:
    frame_paths = sorted(frame_dir.glob("frame_*.png"))
    if not frame_paths:
        raise RuntimeError(f"No frames found in: {frame_dir}")

    first_frame = cv2.imread(str(frame_paths[0]))
    if first_frame is None:
        raise RuntimeError(f"Could not read first frame: {frame_paths[0]}")

    height, width = first_frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    if not video_writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_path}")

    for frame_path in tqdm(frame_paths, desc=f"Creating {output_path.name}"):
        frame_bgr = cv2.imread(str(frame_path))
        if frame_bgr is None:
            raise RuntimeError(f"Could not read frame: {frame_path}")
        if frame_bgr.shape[:2] != (height, width):
            raise RuntimeError(f"Unexpected frame size in: {frame_path}")
        video_writer.write(frame_bgr)

    video_writer.release()
    return output_path


def prepare_training_frames(config: ProjectConfig) -> None:
    config.create_folders()
    video_path = get_first_video(config.raw_dir)
    info = extract_clean_frames(config)
    fps = float(info["fps"])
    frames_to_video(config.clean_frames_dir, config.output_dir / "clean_resized_video.mp4", fps)
    add_gaussian_noise(config)
    frames_to_video(config.noisy_frames_dir, config.output_dir / "noisy_video.mp4", fps)
    print(f"Prepared frames from: {video_path}")
