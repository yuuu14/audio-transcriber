import torch
import soundfile as sf
import os
import sys
import logging
import gc
from speechbrain.inference import EncoderDecoderASR

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

audio_file = "./asr/data/AU-20251013-2029-4600.hi.wav"
output_file = "./asr/data/tagesschau-10-14.txt"

def main():
    try:
        logger.info("Starting simplified transcription with memory management...")

        # Check if input file exists
        if not os.path.exists(audio_file):
            raise FileNotFoundError(f"Audio file not found: {audio_file}")

        logger.info(f"Audio file found: {audio_file}")

        # Clear any existing memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Load model with minimal run options
        logger.info("Loading ASR model...")
        asr_model = EncoderDecoderASR.from_hparams(
            source="jfreiwa/asr-crdnn-german",
            savedir="pretrained_models/asr-crdnn-german",
            run_opts={"device": "cpu"}
        )
        logger.info("Model loaded successfully")

        # Get audio duration first
        logger.info("Loading audio file info...")
        audio_info = sf.info(audio_file)
        duration = audio_info.duration
        logger.info(f"Audio duration: {duration/60:.1f} minutes")

        # Transcribe with memory monitoring
        logger.info("Starting transcription...")
        logger.info(f"Memory before transcription: {torch.cuda.memory_allocated() if torch.cuda.is_available() else 'CPU mode'}")

        transcription_text = asr_model.transcribe_file(audio_file)

        logger.info(f"Memory after transcription: {torch.cuda.memory_allocated() if torch.cuda.is_available() else 'CPU mode'}")

        # Clean up model to free memory
        del asr_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Save result
        logger.info("Saving transcription...")
        with open(output_file, "w", encoding='utf-8') as f:
            f.write(transcription_text)

        logger.info(f"Transcription completed and saved to: {output_file}")
        print(f"Success! Transcription saved to {output_file}")

        # Show preview
        preview_length = min(200, len(transcription_text))
        print(f"\nPreview (first {preview_length} chars):")
        print(transcription_text[:preview_length] + ("..." if len(transcription_text) > preview_length else ""))

    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        import traceback
        logger.error(f"Full error: {traceback.format_exc()}")
        sys.exit(1)

if __name__ == "__main__":
    main()