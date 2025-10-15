#!/usr/bin/env python3
import glob
from datetime import datetime, timedelta
from pathlib import Path

PROMPT_TEMPLATE = """You are given the transcript of today's Tagesschau broadcast.

# Your tasks:
Correct grammatical errors (e.g., missing articles, verb agreement, punctuation).
Insert any clearly missing words that are necessary for grammatical completeness.
Break the text into logical paragraphs to improve readability in Markdown.
Important: Do not rephrase, summarize, embellish, or alter the original meaning, tone, or factual content in any way. Changes must be minimal and strictly limited to the above.

# Original transcript:
{transcript}

# Return only the refined transcript—no additional commentary, headings, or formatting beyond basic Markdown paragraphs."""

def read_tagesschau_transcript():
    """Read the transcript from asr/data/tageschau*.txt file"""
    yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y%m%d")
    # Get the directory containing this script
    script_dir = Path(__file__).parent
    # Go up one level to find asr/data
    data_dir = script_dir.parent / "asr" / "transcript"

    # Find tagesschau*.txt files
    pattern = str(data_dir / f"tagesschau-{yesterday}*.txt")
    files = glob.glob(pattern)

    if not files:
        raise FileNotFoundError(f"No tagesschau*.txt files found in {data_dir}")

    # Use the first (and likely only) matching file
    transcript_file = files[0]

    with open(transcript_file, 'r', encoding='utf-8') as f:
        transcript = f.read()

    return transcript

def get_prompt_with_transcript():
    """Get the formatted prompt with the transcript inserted"""
    transcript = read_tagesschau_transcript()
    return PROMPT_TEMPLATE.format(transcript=transcript)

if __name__ == "__main__":
    try:
        prompt = get_prompt_with_transcript()
        print("Generated prompt:")
        print("-" * 50)
        print(prompt)
        print("-" * 50)
    except FileNotFoundError as e:
        print(f"Error: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")