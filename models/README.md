# AI Models Directory

Pretrained YOLO weights are stored locally in this folder so the application can run **100% offline** after the initial download.

Model weight files (`*.pt`, `*.onnx`, `*.engine`) are intentionally excluded from Git via `.gitignore` to keep the repository lightweight.

## Recommended Models (RTX 4050 6GB VRAM)

| Model | Parameters | Size | Best For |
| --- | --- | --- | --- |
| `yolo11n.pt` (Default) | ~2.6M | ~5.4 MB | Highest speed & lowest VRAM usage (real-time webcam & HD video) |
| `yolov8n.pt` | ~3.2M | ~6.2 MB | Lightweight classic YOLOv8 nano |
| `yolo11s.pt` | ~9.4M | ~18.4 MB | Higher accuracy on small/distant objects while staying real-time |
| `yolov8s.pt` | ~11.2M | ~21.5 MB | Balanced YOLOv8 small |

## Downloading Models for Offline Use

Run the bundled model downloader once while connected to the internet:

```powershell
python -c "from detector import ensure_model_downloaded; ensure_model_downloaded('yolo11n.pt')"
```

Or simply launch the dashboard (`streamlit run app.py`) — the selected model is downloaded automatically into `models/` on first use and loaded locally on all subsequent runs.
