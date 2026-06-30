import cv2
import numpy as np
import torch
from tqdm.auto import tqdm

from config import ProjectConfig
from models.unet import UNet2D
from utils.files import clear_matching_files


def denoise_frames(config: ProjectConfig) -> int:
    config.create_folders()
    if not config.best_checkpoint_path.exists():
        raise FileNotFoundError(f"Best model checkpoint was not found: {config.best_checkpoint_path}")

    clear_matching_files(config.denoised_frames_dir, "frame_*.png")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet2D().to(device)
    checkpoint = torch.load(config.best_checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_noisy_paths = sorted(config.noisy_frames_dir.glob("frame_*.png"))
    if not all_noisy_paths:
        raise RuntimeError(f"No noisy frames were found in: {config.noisy_frames_dir}")

    saved_count = 0
    with torch.no_grad():
        for start_index in tqdm(
            range(0, len(all_noisy_paths), config.inference_batch_size),
            desc="Denoising frames",
        ):
            batch_paths = all_noisy_paths[start_index : start_index + config.inference_batch_size]
            noisy_batch = torch.stack([_read_noisy_tensor(path) for path in batch_paths]).to(device)
            predicted_batch = model(noisy_batch).cpu().numpy()

            for predicted_rgb, noisy_path in zip(predicted_batch, batch_paths):
                predicted_rgb = np.transpose(predicted_rgb, (1, 2, 0))
                predicted_rgb = np.clip(predicted_rgb * 255.0, 0, 255).astype(np.uint8)
                predicted_bgr = cv2.cvtColor(predicted_rgb, cv2.COLOR_RGB2BGR)
                output_path = config.denoised_frames_dir / noisy_path.name

                if not cv2.imwrite(str(output_path), predicted_bgr):
                    raise RuntimeError(f"Could not save denoised frame: {output_path}")
                saved_count += 1

    print(f"Denoised frames saved: {saved_count}")
    return saved_count


def apply_temporal_average(config: ProjectConfig) -> int:
    clear_matching_files(config.temporal_frames_dir, "frame_*.png")
    denoised_frame_paths = sorted(config.denoised_frames_dir.glob("frame_*.png"))

    if len(denoised_frame_paths) < 3:
        raise RuntimeError("Need at least 3 denoised frames for temporal averaging.")

    saved_count = 0
    for frame_index in tqdm(range(len(denoised_frame_paths)), desc="Applying temporal averaging"):
        previous_index = max(frame_index - 1, 0)
        next_index = min(frame_index + 1, len(denoised_frame_paths) - 1)

        previous_bgr = _read_frame(denoised_frame_paths[previous_index])
        current_bgr = _read_frame(denoised_frame_paths[frame_index])
        next_bgr = _read_frame(denoised_frame_paths[next_index])

        averaged_float = (
            previous_bgr.astype(np.float32)
            + current_bgr.astype(np.float32)
            + next_bgr.astype(np.float32)
        ) / 3.0
        averaged_bgr = np.clip(averaged_float, 0, 255).astype(np.uint8)
        output_path = config.temporal_frames_dir / denoised_frame_paths[frame_index].name

        if not cv2.imwrite(str(output_path), averaged_bgr):
            raise RuntimeError(f"Could not save temporal-average frame: {output_path}")
        saved_count += 1

    print(f"Temporally-smoothed frames saved: {saved_count}")
    return saved_count


def _read_noisy_tensor(path):
    noisy_bgr = _read_frame(path)
    noisy_rgb = cv2.cvtColor(noisy_bgr, cv2.COLOR_BGR2RGB)
    noisy_rgb = noisy_rgb.astype(np.float32) / 255.0
    return torch.from_numpy(noisy_rgb.transpose(2, 0, 1))


def _read_frame(path):
    frame_bgr = cv2.imread(str(path))
    if frame_bgr is None:
        raise RuntimeError(f"Could not read frame: {path}")
    return frame_bgr
