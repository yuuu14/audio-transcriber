import whisper
import glob
import click
from datetime import datetime, timedelta

# Find audio file using glob pattern AU-{%Y%m%d}*.mp3
yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y%m%d")
audio_pattern = f"./asr/audio/AU-{yesterday}*.mp3"
audio_files = glob.glob(audio_pattern)
audio_file = audio_files[0] if audio_files else None

# Generate output filename with today's date
output_file = f"./asr/transcript/tagesschau-{yesterday}.txt"


def transcribe_and_save(
    audio_path: str | None = audio_file,
    output_path: str = output_file,
):
    if audio_path is None:
        click.echo(f"No audio file found matching pattern: {audio_pattern}")
        exit(1)

    model = whisper.load_model("turbo")
    result = model.transcribe(audio_path)
    transcription_text = result["text"]

    with open(output_path, "w", encoding='utf-8') as f:
        f.write(transcription_text) # type: ignore

@click.command()
@click.option(
    "-a", "--audio",
    type=click.Path(exists=True),
    help="Path to audio file (default: auto-find yesterday's tagesschau)"
)
@click.option(
    "-o", "--output",
    type=click.Path(),
    help="Path to output transcript file (default: ./asr/transcript/tagesschau-{yesterday}.txt)"
)
def main(audio: str | None, output: str | None):
    """Transcribe audio using OpenAI Whisper."""
    # Use provided args or fall back to defaults
    audio_path = audio if audio else audio_file
    output_path = output if output else output_file

    transcribe_and_save(audio_path, output_path)

if __name__ == "__main__":
    main()
