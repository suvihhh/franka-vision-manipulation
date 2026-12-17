"""OpenCV ChArUco compatibility helpers, with no ROS dependency."""

import cv2


def make_dictionary(name: str):
    attr = f"DICT_{name.upper()}"
    if not hasattr(cv2.aruco, attr):
        valid = sorted(x[5:] for x in dir(cv2.aruco) if x.startswith("DICT_"))
        raise ValueError(f"Unknown dictionary {name!r}; valid values include: {valid}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, attr))


def make_charuco_board(
    squares_x: int,
    squares_y: int,
    square_length: float,
    marker_length: float,
    dictionary,
):
    if squares_x < 3 or squares_y < 3 or not 0 < marker_length < square_length:
        raise ValueError("Need >=3 squares per axis and 0 < marker_length < square_length")
    # OpenCV >= 4.7 uses a constructor; older releases use *_create().
    if hasattr(cv2.aruco, "CharucoBoard"):
        try:
            return cv2.aruco.CharucoBoard(
                (squares_x, squares_y), square_length, marker_length, dictionary
            )
        except TypeError:
            pass
    return cv2.aruco.CharucoBoard_create(
        squares_x, squares_y, square_length, marker_length, dictionary
    )
