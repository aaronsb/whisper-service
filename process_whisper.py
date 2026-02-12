#!/usr/bin/env python3
"""
Process Whisper JSON transcript files to extract plain text.
Supports diarized output with speaker labels.
"""

import json
import argparse
from pathlib import Path


def process_json_file(json_path: Path, include_speakers: bool = False) -> None:
    """Process a single JSON file and create corresponding txt file."""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        output_path = json_path.with_suffix('.txt')

        with open(output_path, 'w', encoding='utf-8') as f:
            if include_speakers and _has_speakers(data):
                # Write diarized output with speaker labels
                f.write(_format_diarized(data))
            else:
                # Write plain text
                f.write(data['text'])

        print(f"Processed: {json_path} -> {output_path}")

    except Exception as e:
        print(f"Error processing {json_path}: {str(e)}")


def _has_speakers(data: dict) -> bool:
    """Check if transcript data contains speaker labels."""
    segments = data.get("segments", [])
    return any("speaker" in seg for seg in segments)


def _format_diarized(data: dict) -> str:
    """Format transcript with speaker labels."""
    lines = []
    current_speaker = None

    for segment in data.get("segments", []):
        speaker = segment.get("speaker", "")
        text = segment.get("text", "").strip()
        if not text:
            continue

        if speaker != current_speaker:
            current_speaker = speaker
            lines.append(f"\n[{speaker}]")

        lines.append(text)

    return "\n".join(lines).strip()


def process_directory(directory: Path, include_speakers: bool = False) -> None:
    """Recursively process all JSON files in directory and subdirectories."""
    json_files = list(directory.rglob("*.json"))

    if not json_files:
        print(f"No JSON files found in {directory}")
        return

    print(f"Found {len(json_files)} JSON files to process")

    for json_file in json_files:
        process_json_file(json_file, include_speakers)


def main():
    parser = argparse.ArgumentParser(description='Process Whisper JSON files to extract transcripts')
    parser.add_argument('--dir', type=str, default='.',
                        help='Directory to process (default: current directory)')
    parser.add_argument('--speakers', action='store_true',
                        help='Include speaker labels in output (for diarized transcripts)')

    args = parser.parse_args()

    directory = Path(args.dir)

    if not directory.exists():
        print(f"Error: Directory '{directory}' does not exist")
        return

    if not directory.is_dir():
        print(f"Error: '{directory}' is not a directory")
        return

    process_directory(directory, include_speakers=args.speakers)
    print("Processing complete!")


if __name__ == "__main__":
    main()
