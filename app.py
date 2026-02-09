import gradio as gr
from tabs.vo_subtitles import vo_subtitles_tab
from tabs.multilingual import multilingual_tab
from tabs.transcription import transcription_tab

def how_it_works_tab():
    with gr.TabItem("How It Works", elem_classes="gradio-tabitem"):
        gr.Markdown("## How It Works", elem_classes="gradio-markdown")
        with gr.Group(elem_classes="gradio-group"):
            gr.Markdown(
                """
                <div style='padding: 20px;'>
                This app generates subtitles for videos using Voxtral Transcribe 2.0. It supports word-level timestamps, speaker diarization, multi-language translation, and SRT file export.

                ### **1. VO Subtitles**
                **Purpose:** Generate subtitles with word-level precision and optional speaker diarization.

                **How it works:**
                1. **Upload a Video:** Select a video file (MP4, MOV, or AVI).
                2. **Audio Extraction:** The app extracts the audio using `ffmpeg`.
                3. **API Calls:** Two calls to Voxtral — one with diarization for speaker identification, one with word-level granularity for precise timestamps.
                4. **Mapping Speakers to Words:** Each word is matched to a speaker using segment-level diarization.
                5. **SRT Export:** A downloadable `.srt` file is generated, named after your video.
                6. **Video Overlay (optional):** If "SRT only" is unchecked, subtitles are burned into the video with customizable font, size, alignment, and speaker colors.
                7. **Output:** SRT file download, optional processed video, and raw subtitle preview.

                ### **2. Multilingual Subtitles**
                **Purpose:** Translate subtitles into multiple languages simultaneously.

                **How it works:**
                1. **Upload a Video:** Select a video file (MP4, MOV, or AVI).
                2. **Select Languages:** Choose one or more target languages (French, English, Spanish, German selected by default).
                3. **Transcription & Translation:** Audio is transcribed via Voxtral, then translated into each selected language using Mistral Small.
                4. **SRT Export:** One `.srt` file per language, named `VideoTitle_Language.srt`. Multiple languages are bundled into a `.zip` file.
                5. **Video Overlay (optional):** If "SRT only" is unchecked, the first selected language is burned into the video.
                6. **Output:** SRT/ZIP download, optional processed video, and subtitle preview.

                ### **3. Transcription**
                **Purpose:** Generate a text transcription with optional speaker diarization and SRT export.

                **How it works:**
                1. **Upload Audio/Video:** Select an audio or video file (MP3, WAV, MP4, MOV, or AVI).
                2. **Transcription:** Audio is transcribed with segment-level timestamps via Voxtral.
                3. **SRT Export:** A downloadable `.srt` file is generated from the transcription segments.
                4. **Output:** Formatted transcription (color-coded by speaker if diarization is enabled) and SRT file download.

                </div>
                """,
                elem_classes="gradio-markdown"
            )

with open("styles.css", "r") as f:
    css = f.read()

with gr.Blocks(title="Voxtral Subtitles — Transcribe, Translate & Export SRT", css=css) as demo:
    gr.Markdown("# Voxtral Subtitles\n\nTranscribe, translate, and export subtitles using Voxtral Transcribe 2.0. Supports word-level timestamps, speaker diarization, multi-language SRT export, and optional video burn-in.", elem_classes="gradio-markdown")

    with gr.Tabs(elem_classes="gradio-tab"):
        vo_subtitles_tab()
        multilingual_tab()
        transcription_tab()
        how_it_works_tab()

    gr.Markdown("Made by [gonzague](http://github.com/gonzague/) — Powered by [Voxtral](https://mistral.ai/) & [Gradio](https://gradio.app/)", elem_classes="gradio-markdown")

demo.launch(debug=True)
