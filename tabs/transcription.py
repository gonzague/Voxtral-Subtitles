import gradio as gr
from utils import *

def process_transcription(video_file, diarize=True, progress=gr.Progress()):
    try:
        cleanup_files()
        video_path = video_file.name
        video_title = sanitize_filename(os.path.splitext(os.path.basename(video_path))[0])
        progress(0.1, desc="Extracting audio from video...")
        audio_path = extract_audio_from_video(video_path)

        progress(0.5, desc="Transcribing audio...")
        transcription_response = transcribe_audio(
            audio_path,
            granularity="segment",
            diarize=diarize
        )
        segments = transcription_response.get("segments", [])

        if not segments:
            text = transcription_response.get("text", "")
            if not text:
                return (
                    gr.HTML(value="<div style='color: #FF5733; background: #121212; padding: 10px; border-radius: 8px;'>No transcription found.</div>", visible=True),
                    gr.File(visible=False)
                )
            html_output = f"<div style='white-space: pre-wrap; font-size: 16px; line-height: 1.5; color: #FFFFFF; background: #121212; padding: 10px; border-radius: 8px;'>{text}</div>"
            return gr.HTML(value=html_output, visible=True), gr.File(visible=False)

        # Build subtitle tuples and HTML
        subtitles = []
        unique_speakers = set()
        for seg in segments:
            start = seg["start"]
            end = seg["end"]
            text = seg.get("text", "")
            speaker = seg.get("speaker_id", "speaker_null")
            subtitles.append((start, end, text, speaker))
            unique_speakers.add(speaker)

        default_colors = [
            "#00FF00", "#FF00FF", "#00FFFF", "#FF0000", "#FFFF00", "#0000FF",
            "#FF8000", "#8000FF", "#00FF80", "#FF0080", "#80FF00", "#0080FF",
        ]
        speaker_colors = {}
        for i, speaker in enumerate(unique_speakers):
            speaker_colors[speaker] = default_colors[i % len(default_colors)]
        speaker_colors["speaker_null"] = "#FFFFFF"

        if diarize:
            html_output = "<div style='white-space: pre-wrap; font-size: 16px; line-height: 1.5; background: #121212; padding: 10px; border-radius: 8px;'>"
            for seg in segments:
                speaker = seg.get("speaker_id", "speaker_null")
                text = seg.get("text", "")
                color = speaker_colors.get(speaker, "#FFFFFF")
                html_output += f"<span style='color: {color};'><b>{speaker}:</b> {text}</span><br/>"
            html_output += "</div>"
        else:
            full_text = " ".join(seg.get("text", "") for seg in segments)
            html_output = f"<div style='white-space: pre-wrap; font-size: 16px; line-height: 1.5; color: #FFFFFF; background: #121212; padding: 10px; border-radius: 8px;'>{full_text}</div>"

        srt_path = create_srt_file(subtitles, srt_path=f"{video_title}.srt")

        progress(1.0, desc="Done.")
        return gr.HTML(value=html_output, visible=True), gr.File(visible=True, value=srt_path)
    except Exception as e:
        cleanup_files()
        progress(0, desc=f"Error: {str(e)}")
        return (
            gr.HTML(value=f"<div style='color: #FF5733; background: #121212; padding: 10px; border-radius: 8px;'>{str(e)}</div>", visible=True),
            gr.File(visible=False)
        )

def transcription_tab():
    with gr.TabItem("Transcription", elem_classes="gradio-tabitem"):
        gr.Markdown("## Transcription", elem_classes="gradio-markdown")
        gr.Markdown("Upload an audio or video file to generate a transcription with downloadable SRT.", elem_classes="gradio-markdown")

        with gr.Row():
            with gr.Column(scale=1, elem_classes="input-column"):
                audio_input = gr.File(
                    label="Upload Audio/Video",
                    type="filepath",
                    file_types=[".mp3", ".wav", ".mp4", ".mov", ".avi"],
                    elem_classes="gradio-file"
                )
                diarize_checkbox = gr.Checkbox(
                    label="Enable Speaker Diarization",
                    value=True,
                    info="Check to identify and color-code different speakers. Uncheck for raw text output.",
                    elem_classes="gradio-checkbox"
                )
                submit_btn = gr.Button("Transcribe", variant="primary", elem_classes="gradio-button")

        with gr.Column(scale=2, elem_classes="output-column"):
            transcription_output = gr.HTML(label="Transcription", visible=True)
            srt_output = gr.File(
                label="Download SRT File",
                visible=False,
                elem_classes="gradio-file"
            )

        with gr.Row():
            gr.Examples(
                examples=[
                    ["examples/short_example.mp4", False],
                    ["examples/talk_example.mp4", True],
                ],
                inputs=[audio_input, diarize_checkbox],
                outputs=[transcription_output, srt_output],
                fn=process_transcription,
                cache_examples=False,
                label="Try an Example",
            )

        submit_btn.click(
            fn=process_transcription,
            inputs=[audio_input, diarize_checkbox],
            outputs=[transcription_output, srt_output],
            api_name="transcribe_audio"
        )
