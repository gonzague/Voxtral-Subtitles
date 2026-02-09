---
title: Voxtral Subtitles
emoji: 💻
colorFrom: pink
colorTo: gray
sdk: gradio
sdk_version: 6.2.0
app_file: app.py
pinned: false
short_description: Create subtitles using Voxtral.
---

# Voxtral Subtitles

A Gradio app for generating, translating, and exporting subtitles using [Voxtral Transcribe 2.0](https://mistral.ai/) by Mistral AI.

## Features

- **VO Subtitles** — Word-level subtitle generation with speaker diarization and per-word highlighting
- **Multilingual Subtitles** — Translate subtitles into multiple languages at once (French, English, Spanish, German by default)
- **Transcription** — Plain text transcription with optional speaker diarization
- **SRT Export** — Download `.srt` files from any tab, named after your video file
- **SRT-only mode** — Skip the slow video burn-in and just get the subtitle files
- **ZIP download** — When translating to multiple languages, all SRTs are bundled into a `.zip`
- **Customizable styling** — Font, size, alignment, speaker colors for video overlay

## Setup

```bash
# Clone the repo
git clone https://github.com/gonzague/Voxtral-Subtitles.git
cd Voxtral-Subtitles

# Install dependencies (requires Python 3.10+)
uv venv .venv --python 3.12
uv pip install -r requirements.txt -p .venv/bin/python

# Set your Mistral API key
export MISTRAL_API_KEY="your-key-here"

# Run
.venv/bin/python app.py
```

Requires `ffmpeg` installed on your system.

The app will be available at http://localhost:7860.

## Changes from the original Hugging Face Space

This is a fork of [pandora-s/Voxtral-Subtitles](https://huggingface.co/spaces/pandora-s/Voxtral-Subtitles) with the following additions:

### New features
- **SRT file export** in all three tabs (VO Subtitles, Multilingual, Transcription)
- **SRT-only mode** — checkbox to skip video overlay and just generate subtitle files
- **Multi-language selection** — the Multilingual tab now supports selecting multiple target languages at once
- **ZIP download** — multiple SRT files are bundled into a single `.zip` for convenience
- **Video title in filenames** — SRT files are named after the uploaded video (e.g. `MyVideo_French.srt`)
- **Filename sanitization** — special characters in video names are handled safely

### Code cleanup
- Removed unused dependencies (`levenshtein`, `opencv-python`, `ffmpeg-python`, `python-dotenv`)
- Deduplicated `run_with_timeout` into a single shared function in `utils.py`
- Removed unused `Levenshtein` import
- Disabled example caching for faster startup
- Updated app title, description, and "How It Works" documentation

## License

Based on the original work by [pandora-s](https://huggingface.co/spaces/pandora-s/Voxtral-Subtitles).
