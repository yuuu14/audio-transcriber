import torch
import soundfile as sf
import os
import sys
import logging
import tempfile
import math
from speechbrain.inference import EncoderDecoderASR

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

audio_file = "./asr/data/AU-20251013-2029-4600.hi.wav"
output_file = "./asr/data/tagesschau-10-14.txt"

def split_audio_file(input_file, chunk_duration_sec=300):
    """Split audio file into smaller chunks"""
    logger.info(f"Splitting audio into {chunk_duration_sec}s chunks...")

    audio_data, sample_rate = sf.read(input_file)
    total_duration = len(audio_data) / sample_rate
    chunk_samples = chunk_duration_sec * sample_rate

    chunks = []
    num_chunks = math.ceil(total_duration / chunk_duration_sec)

    # Create chunks in the asr/data directory instead of temp
    chunk_dir = "./asr/data/chunks"
    os.makedirs(chunk_dir, exist_ok=True)

    for i in range(num_chunks):
        start_sample = i * chunk_samples
        end_sample = min((i + 1) * chunk_samples, len(audio_data))

        chunk_data = audio_data[int(start_sample):int(end_sample)]
        chunk_file = os.path.join(chunk_dir, f"chunk_{i:03d}.wav")

        sf.write(chunk_file, chunk_data, sample_rate)
        chunks.append(chunk_file)

        logger.info(f"Created chunk {i+1}/{num_chunks} ({end_sample-start_sample:.0f} samples)")

    return chunks, chunk_dir

def transcribe_with_retry(model, audio_file, max_retries=3):
    """Transcribe with retry logic"""
    for attempt in range(max_retries):
        try:
            logger.info(f"Transcribing attempt {attempt + 1}/{max_retries}")
            result = model.transcribe_file(audio_file)
            return result
        except Exception as e:
            logger.warning(f"Attempt {attempt + 1} failed: {e}")
            if attempt == max_retries - 1:
                raise
            continue

def main():
    try:
        logger.info("Starting chunked transcription process...")

        # Check if input file exists
        if not os.path.exists(audio_file):
            raise FileNotFoundError(f"Audio file not found: {audio_file}")

        # Load model once
        logger.info("Loading ASR model...")
        asr_model = EncoderDecoderASR.from_hparams(
            source="jfreiwa/asr-crdnn-german",
            savedir="pretrained_models/asr-crdnn-german",
            run_opts={"device": "cpu"},
        )
        logger.info("Model loaded successfully")

        # Get audio info
        audio_info = sf.info(audio_file)
        duration = audio_info.duration
        logger.info(f"Audio duration: {duration/60:.1f} minutes")

        # Split into 5-minute chunks
        temp_dir = ""
        chunks = []
        try:
            chunks, temp_dir = split_audio_file(audio_file, chunk_duration_sec=300)

            all_transcriptions = []
            total_chunks = len(chunks)

            for i, chunk_file in enumerate(chunks):
                logger.info(f"Processing chunk {i+1}/{total_chunks} ({chunk_file})")

                try:
                    chunk_transcription = transcribe_with_retry(asr_model, chunk_file)
                    print("###" + chunk_transcription) # type: ignore
                    all_transcriptions.append(chunk_transcription)
                    logger.info(f"Chunk {i+1} completed successfully")

                except Exception as e:
                    logger.error(f"Failed to transcribe chunk {i+1}: {e}")
                    all_transcriptions.append(f"[ERROR: Chunk {i+1} failed - {str(e)}]")
        finally:
            # Clean up chunk directory
            if temp_dir and os.path.exists(temp_dir):
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)

        # Combine all transcriptions
        final_transcription = "\n\n".join(all_transcriptions)

        # Save result
        logger.info("Saving combined transcription...")
        with open(output_file, "w", encoding='utf-8') as f:
            f.write(final_transcription)

        logger.info(f"Chunked transcription completed and saved to: {output_file}")
        print(f"Success! Transcription saved to {output_file}")
        print(f"Processed {total_chunks} chunks")

    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()