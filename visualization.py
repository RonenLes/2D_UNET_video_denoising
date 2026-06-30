import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))

import cv2
import matplotlib.pyplot as plt

from config import ProjectConfig


def show_frame_comparison(config: ProjectConfig, frame_number: int | None = None) -> None:
    clean_paths = sorted(config.clean_frames_dir.glob("frame_*.png"))
    if not clean_paths:
        raise RuntimeError(f"No clean frames found in: {config.clean_frames_dir}")

    if frame_number is None:
        frame_number = len(clean_paths) // 2

    frame_name = f"frame_{frame_number:05d}.png"
    paths = {
        "1. Clean Target": config.clean_frames_dir / frame_name,
        "2. Noisy Input": config.noisy_frames_dir / frame_name,
        "3. U-Net Only": config.denoised_frames_dir / frame_name,
        "4. U-Net + Temporal Average": config.temporal_frames_dir / frame_name,
    }

    images = {}
    for title, path in paths.items():
        image_bgr = cv2.imread(str(path))
        if image_bgr is None:
            raise RuntimeError(f"Could not read {title} image: {path}")
        images[title] = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(18, 8))
    for index, (title, image_rgb) in enumerate(images.items(), start=1):
        plt.subplot(1, 4, index)
        plt.imshow(image_rgb)
        plt.title(title)
        plt.axis("off")

    plt.suptitle(f"Frame Comparison: {frame_name}", fontsize=16)
    plt.tight_layout()
    plt.show()
