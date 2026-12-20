# Sample Videos

Place your test videos (`.mp4`, `.avi`, `.mov`, `.mkv`) in this folder for quick testing in the **Video Analysis** page.

Video binaries are excluded from Git via `.gitignore` to avoid committing large or personal media files.

## Recommended Free Public Test Videos

You can test the system using any royalty-free traffic or pedestrian street footage from:

- [Pexels Free Traffic & Street Videos](https://www.pexels.com/search/videos/street%20traffic/)
- [Pixabay Free Pedestrian & Vehicle Videos](https://pixabay.com/videos/search/traffic/)
- [MOTChallenge Benchmark Sequences](https://motchallenge.net/) (academic multi-object tracking benchmark)

## Built-in Offline Synthetic Demo Generator

You can also generate a local multi-object test video offline (no downloads required) using:

```powershell
python -m utils.sample_generator
```

This creates `sample_videos/demo_traffic.mp4` for quick pipeline verification.
