"""
Entry point. Nothing lives here except CLI parsing -- all behavior is in
app.py and the modules it wires together.
"""

import argparse

from app import HandFrameApp


def parse_args():
    ap = argparse.ArgumentParser(description="HandFrame AI")
    ap.add_argument("--source", default="0",
                     help="webcam index or path to a video file")
    ap.add_argument("--alt", default=None,
                     help="path to a video to show inside the keyframe; "
                          "defaults to a filtered copy of the main feed")
    ap.add_argument("--headless", action="store_true",
                     help="no display window (for testing / servers)")
    ap.add_argument("--out", default=None,
                     help="write output video to this path")
    ap.add_argument("--seconds", type=float, default=None,
                     help="stop after N seconds (useful for headless testing)")
    return ap.parse_args()


def main():
    args = parse_args()
    app = HandFrameApp(args)
    app.run()


if __name__ == "__main__":
    main()
