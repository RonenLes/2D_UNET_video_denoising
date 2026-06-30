# Video Denoising

Local VS Code version of the Colab video denoising notebook.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Put one `.mp4` file in `data/raw`, then run:

```powershell
python main.py all
```

Useful individual commands:

```powershell
python main.py prepare
python main.py train
python main.py evaluate
python main.py denoise
python main.py temporal
python main.py video
python main.py compare
python main.py clean-outputs
```

Outputs are written to `data/output`, and checkpoints are written to `checkpoints`.

`clean-outputs` deletes generated `frame_*.png` files from the clean, noisy,
denoised, and temporal frame folders. It also deletes generated `.mp4` files
from `data/output`. It does not delete raw videos or checkpoints.
