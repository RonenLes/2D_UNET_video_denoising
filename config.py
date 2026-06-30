from dataclasses import dataclass
from pathlib import Path


@dataclass
class ProjectConfig:
    project_dir: Path = Path(__file__).resolve().parent
    frame_stride: int = 1
    target_width: int = 288
    target_height: int = 512
    noise_std: float = 25.0
    random_seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    batch_size: int = 4
    inference_batch_size: int = 4
    epochs: int = 15
    learning_rate: float = 0.001
    load_previous_checkpoint: bool = True

    @property
    def raw_dir(self) -> Path:
        return self.project_dir / "data" / "raw"

    @property
    def clean_frames_dir(self) -> Path:
        return self.project_dir / "data" / "clean_frames"

    @property
    def noisy_frames_dir(self) -> Path:
        return self.project_dir / "data" / "noisy_frames"

    @property
    def output_dir(self) -> Path:
        return self.project_dir / "data" / "output"

    @property
    def checkpoints_dir(self) -> Path:
        return self.project_dir / "checkpoints"

    @property
    def models_dir(self) -> Path:
        return self.project_dir / "models"

    @property
    def denoised_frames_dir(self) -> Path:
        return self.output_dir / "denoised_frames"

    @property
    def temporal_frames_dir(self) -> Path:
        return self.output_dir / "temporal_average_frames"

    @property
    def best_checkpoint_path(self) -> Path:
        return self.checkpoints_dir / "best_unet2d_denoiser.pth"

    @property
    def final_checkpoint_path(self) -> Path:
        return self.checkpoints_dir / "final_unet2d_denoiser.pth"

    def create_folders(self) -> None:
        for folder in [
            self.raw_dir,
            self.clean_frames_dir,
            self.noisy_frames_dir,
            self.output_dir,
            self.checkpoints_dir,
            self.models_dir,
            self.denoised_frames_dir,
            self.temporal_frames_dir,
        ]:
            folder.mkdir(parents=True, exist_ok=True)
