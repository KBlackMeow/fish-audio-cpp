#!/usr/bin/env python3
"""Fail if a generated WAV file does not look like speech output.

  python scripts/check_wav.py out.wav [--min-seconds S]
  python scripts/check_wav.py out.wav --same-as other.wav

Checks the format (mono 16-bit 44.1 kHz), a minimum duration, that the audio is
neither silent nor mostly clipped, and optionally that two runs with the same
seed produced identical bytes. It does not judge what is being said.
"""
import argparse
import array
import math
import sys
import wave

SAMPLE_RATE = 44100
MIN_RMS = 0.005            # of full scale; speech is typically 0.02 - 0.2
MAX_CLIPPED_FRACTION = 0.005


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("wav")
    parser.add_argument("--min-seconds", type=float, default=1.0)
    parser.add_argument("--same-as")
    args = parser.parse_args()

    problems = []
    with wave.open(args.wav, "rb") as f:
        shape = (f.getnchannels(), f.getsampwidth(), f.getframerate())
        frames = f.readframes(f.getnframes())
    if shape != (1, 2, SAMPLE_RATE):
        problems.append("expected mono 16-bit %d Hz, got %s" % (SAMPLE_RATE, shape))
    samples = array.array("h", frames[:len(frames) // 2 * 2])
    if sys.byteorder == "big":
        samples.byteswap()
    seconds = len(samples) / SAMPLE_RATE
    rms = math.sqrt(sum(s * s for s in samples) / max(len(samples), 1)) / 32768
    clipped = sum(abs(s) >= 32767 for s in samples) / max(len(samples), 1)
    if seconds < args.min_seconds:
        problems.append("only %.2f s long" % seconds)
    if rms < MIN_RMS:
        problems.append("nearly silent (RMS %.5f)" % rms)
    if clipped > MAX_CLIPPED_FRACTION:
        problems.append("%.1f%% of the samples are clipped" % (100 * clipped))
    if args.same_as:
        with wave.open(args.same_as, "rb") as f:
            if f.readframes(f.getnframes()) != frames:
                problems.append("differs from %s with the same seed" % args.same_as)

    summary = "%s: %.2f s, RMS %.3f, clipped %.3f%%" % (args.wav, seconds, rms, 100 * clipped)
    if problems:
        print("FAIL " + summary + " -> " + "; ".join(problems), file=sys.stderr)
        return 1
    print("ok   " + summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
