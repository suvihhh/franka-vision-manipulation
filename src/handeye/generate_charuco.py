#!/usr/bin/env python3
"""Generate the ChArUco board used by fr3_handeye_calibrate.py."""

import argparse
from pathlib import Path

import cv2

from charuco_common import make_charuco_board, make_dictionary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="charuco_7x5.png")
    parser.add_argument("--dictionary", default="5X5_100")
    parser.add_argument("--squares-x", type=int, default=7)
    parser.add_argument("--squares-y", type=int, default=5)
    parser.add_argument("--square-length-m", type=float, default=0.030)
    parser.add_argument("--marker-length-m", type=float, default=0.022)
    parser.add_argument("--pixels-per-square", type=int, default=300)
    parser.add_argument("--margin-pixels", type=int, default=60)
    args = parser.parse_args()

    dictionary = make_dictionary(args.dictionary)
    board = make_charuco_board(
        args.squares_x,
        args.squares_y,
        args.square_length_m,
        args.marker_length_m,
        dictionary,
    )
    size = (
        args.squares_x * args.pixels_per_square + 2 * args.margin_pixels,
        args.squares_y * args.pixels_per_square + 2 * args.margin_pixels,
    )
    if hasattr(board, "generateImage"):
        image = board.generateImage(size, marginSize=args.margin_pixels, borderBits=1)
    else:
        image = board.draw(size, marginSize=args.margin_pixels, borderBits=1)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), image):
        raise RuntimeError(f"Could not write {output}")
    width_mm = args.squares_x * args.square_length_m * 1000.0
    height_mm = args.squares_y * args.square_length_m * 1000.0
    print(f"Wrote {output.resolve()}")
    print(f"Print so the BLACK/WHITE grid measures exactly {width_mm:.1f} x {height_mm:.1f} mm")
    print("Do not include the white margin in that measurement.")


if __name__ == "__main__":
    main()
