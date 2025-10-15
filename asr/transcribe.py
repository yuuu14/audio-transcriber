import torch
import soundfile as sf
import os
import sys
import logging
from speechbrain.inference import EncoderDecoderASR

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

audio_file = "./asr/audio/AU-20251013-2029-4600.hi.wav"
output_file = "./asr/transcript/tagesschau-10-14.txt"

def main():
    try:
        logger.info("Starting transcription process...")

        # Check if input file exists
        if not os.path.exists(audio_file):
            raise FileNotFoundError(f"Audio file not found: {audio_file}")

        logger.info(f"Audio file found: {audio_file}")

        # Load model with timeout and memory management
        logger.info("Loading ASR model...")
        asr_model = EncoderDecoderASR.from_hparams(
            source="jfreiwa/asr-crdnn-german",
            savedir="pretrained_models/asr-crdnn-german",
            run_opts={"device": "cpu"},
        )
        logger.info("Model loaded successfully")

        # Get audio duration first
        logger.info("Loading audio file...")
        audio_info = sf.info(audio_file)
        duration = audio_info.duration
        logger.info(f"Audio duration: {duration/60:.1f} minutes")

        # Transcribe with progress indication
        logger.info("Starting transcription...")
        transcription_text = asr_model.transcribe_file(audio_file)

        # Save result
        logger.info("Saving transcription...")
        with open(output_file, "w", encoding='utf-8') as f:
            f.write(transcription_text)

        logger.info(f"Transcription completed and saved to: {output_file}")
        print(f"Success! Transcription saved to {output_file}")

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        sys.exit(1)
    except torch.cuda.OutOfMemoryError as e:
        logger.error(f"GPU out of memory: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
