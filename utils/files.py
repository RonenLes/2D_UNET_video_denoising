from pathlib import Path

from config import ProjectConfig


def clear_matching_files(folder: Path, pattern: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for old_file in folder.glob(pattern):
        old_file.unlink()


def clear_saved_outputs(config: ProjectConfig) -> tuple[int, int]:
    frame_folders = [
        config.clean_frames_dir,
        config.noisy_frames_dir,
        config.denoised_frames_dir,
        config.temporal_frames_dir,
    ]

    deleted_frames = 0
    for folder in frame_folders:
        folder.mkdir(parents=True, exist_ok=True)
        for frame_path in folder.glob("frame_*.png"):
            frame_path.unlink()
            deleted_frames += 1

    deleted_videos = 0
    config.output_dir.mkdir(parents=True, exist_ok=True)
    for video_path in config.output_dir.glob("*.mp4"):
        video_path.unlink()
        deleted_videos += 1

    return deleted_frames, deleted_videos


def get_first_video(raw_dir: Path) -> Path:
    video_files = sorted(raw_dir.glob("*.mp4"))
    if not video_files:
        raise FileNotFoundError(
            f"No .mp4 video was found inside: {raw_dir}\n"
            "Add your video there, or make sure its file extension is .mp4."
        )
    return video_files[0]
