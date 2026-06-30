import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from config import ProjectConfig
from data.dataset import VideoDenoisingDataset
from models.unet import UNet2D


def build_dataloaders(config: ProjectConfig) -> tuple[DataLoader, DataLoader, DataLoader]:
    clean_frame_paths = sorted(config.clean_frames_dir.glob("frame_*.png"))
    noisy_frame_paths = sorted(config.noisy_frames_dir.glob("frame_*.png"))

    if not clean_frame_paths:
        raise RuntimeError(f"No clean frames were found in: {config.clean_frames_dir}")
    if not noisy_frame_paths:
        raise RuntimeError(f"No noisy frames were found in: {config.noisy_frames_dir}")
    if len(clean_frame_paths) != len(noisy_frame_paths):
        raise RuntimeError("Clean and noisy frame counts do not match.")

    total_pairs = len(noisy_frame_paths)
    train_size = int(total_pairs * config.train_ratio)
    val_size = int(total_pairs * config.val_ratio)

    train_dataset = VideoDenoisingDataset(
        noisy_frame_paths[:train_size],
        clean_frame_paths[:train_size],
    )
    val_dataset = VideoDenoisingDataset(
        noisy_frame_paths[train_size : train_size + val_size],
        clean_frame_paths[train_size : train_size + val_size],
    )
    test_dataset = VideoDenoisingDataset(
        noisy_frame_paths[train_size + val_size :],
        clean_frame_paths[train_size + val_size :],
    )

    return (
        DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0),
        DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0),
        DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0),
    )


def train_model(config: ProjectConfig) -> None:
    config.create_folders()
    train_loader, val_loader, _ = build_dataloaders(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet2D().to(device)
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    best_val_loss = float("inf")
    train_losses = []
    val_losses = []
    start_epoch = 0

    if config.load_previous_checkpoint and config.best_checkpoint_path.exists():
        print(f"Loading model checkpoint from: {config.best_checkpoint_path}")
        checkpoint = torch.load(config.best_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"]
        best_val_loss = checkpoint["val_loss"]
        print(f"Resuming from epoch {start_epoch + 1}")

    for epoch in range(start_epoch, config.epochs):
        average_train_loss = _run_epoch(
            model,
            train_loader,
            loss_function,
            device,
            optimizer,
            f"Epoch {epoch + 1}/{config.epochs} - Training",
        )
        train_losses.append(average_train_loss)

        average_val_loss = _run_epoch(
            model,
            val_loader,
            loss_function,
            device,
            None,
            f"Epoch {epoch + 1}/{config.epochs} - Validation",
        )
        val_losses.append(average_val_loss)

        print(
            f"Epoch {epoch + 1}/{config.epochs} | "
            f"Train Loss: {average_train_loss:.6f} | "
            f"Validation Loss: {average_val_loss:.6f}"
        )

        if average_val_loss < best_val_loss:
            best_val_loss = average_val_loss
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": average_train_loss,
                    "val_loss": average_val_loss,
                },
                config.best_checkpoint_path,
            )
            print(f"Saved new best model: {config.best_checkpoint_path}")

    torch.save(
        {
            "epoch": config.epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_losses": train_losses,
            "val_losses": val_losses,
        },
        config.final_checkpoint_path,
    )
    print(f"Saved final model: {config.final_checkpoint_path}")


def evaluate_model(config: ProjectConfig) -> float:
    _, _, test_loader = build_dataloaders(config)
    if not config.best_checkpoint_path.exists():
        raise FileNotFoundError(f"Best model checkpoint was not found: {config.best_checkpoint_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet2D().to(device)
    checkpoint = torch.load(config.best_checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    loss_function = nn.MSELoss()

    test_loss = _run_epoch(
        model,
        test_loader,
        loss_function,
        device,
        None,
        "Test Set Evaluation",
    )
    print(f"Test Loss: {test_loss:.6f}")
    return test_loss


def _run_epoch(
    model: UNet2D,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    description: str,
) -> float:
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_items = 0

    for noisy_batch, clean_batch in (pbar := tqdm(loader, desc=description)):
        noisy_batch = noisy_batch.to(device)
        clean_batch = clean_batch.to(device)

        with torch.set_grad_enabled(is_training):
            if optimizer is not None:
                optimizer.zero_grad()
            predicted_batch = model(noisy_batch)
            loss = loss_function(predicted_batch, clean_batch)
            if optimizer is not None:
                loss.backward()
                optimizer.step()

        batch_size_now = noisy_batch.size(0)
        total_loss += loss.item() * batch_size_now
        total_items += batch_size_now
        pbar.set_postfix(batch_loss=f"{loss.item():.6f}")

    if total_items == 0:
        raise RuntimeError(f"No batches were available for: {description}")
    return total_loss / total_items
