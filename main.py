import argparse

from config import ProjectConfig
from utils.files import get_first_video
from utils.video import frames_to_video, get_video_info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and run a 2D video denoising U-Net.")
    parser.add_argument(
        "command",
        choices=[
            "info",
            "prepare",
            "train",
            "evaluate",
            "denoise",
            "temporal",
            "video",
            "compare",
            "clean-outputs",
            "all",
        ],
        help="Pipeline step to run.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training epoch count.")
    parser.add_argument("--frame", type=int, default=None, help="Frame number for comparison plot.")
    parser.add_argument("--no-resume", action="store_true", help="Train from scratch instead of resuming.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = ProjectConfig()

    if args.epochs is not None:
        config.epochs = args.epochs
    if args.no_resume:
        config.load_previous_checkpoint = False

    config.create_folders()

    if args.command == "info":
        video_path = get_first_video(config.raw_dir)
        info = get_video_info(video_path)
        print(f"File name: {video_path.name}")
        print(f"Frames: {info['frame_count']}")
        print(f"FPS: {info['fps']:.2f}")
        print(f"Resolution: {info['width']} x {info['height']}")
        print(f"Duration: {info['duration_seconds']:.2f} seconds")
    elif args.command == "prepare":
        from utils.video import prepare_training_frames

        prepare_training_frames(config)
    elif args.command == "train":
        from training.trainer import train_model

        train_model(config)
    elif args.command == "evaluate":
        from training.trainer import evaluate_model

        evaluate_model(config)
    elif args.command == "denoise":
        from inference.denoise import denoise_frames

        denoise_frames(config)
    elif args.command == "temporal":
        from inference.denoise import apply_temporal_average

        apply_temporal_average(config)
    elif args.command == "video":
        video_path = get_first_video(config.raw_dir)
        fps = float(get_video_info(video_path)["fps"])
        frames_to_video(
            config.temporal_frames_dir,
            config.output_dir / "final_denoised_temporal_average.mp4",
            fps,
        )
    elif args.command == "compare":
        from visualization import show_frame_comparison

        show_frame_comparison(config, args.frame)
    elif args.command == "clean-outputs":
        from utils.files import clear_saved_outputs

        deleted_frames, deleted_videos = clear_saved_outputs(config)
        print(f"Deleted {deleted_frames} saved frame files.")
        print(f"Deleted {deleted_videos} generated video files.")
    elif args.command == "all":
        from inference.denoise import apply_temporal_average, denoise_frames
        from training.trainer import evaluate_model, train_model
        from utils.video import prepare_training_frames

        prepare_training_frames(config)
        train_model(config)
        evaluate_model(config)
        denoise_frames(config)
        apply_temporal_average(config)
        video_path = get_first_video(config.raw_dir)
        fps = float(get_video_info(video_path)["fps"])
        frames_to_video(
            config.temporal_frames_dir,
            config.output_dir / "final_denoised_temporal_average.mp4",
            fps,
        )


if __name__ == "__main__":
    main()
