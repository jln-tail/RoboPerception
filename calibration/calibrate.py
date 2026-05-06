from pathlib import Path

import cv2
import numpy as np
import yaml


class CameraCalibrator:
    def __init__(self, board_size: tuple[int, int] = (9, 6), square_size: float = 0.025):
        self.board_size = board_size
        self.square_size = square_size
        self.obj_points = []
        self.img_points = []
        self.image_size = None
        self.K = None
        self.dist_coeffs = None
        self.reprojection_error = None

    def add_images(self, image_dir: str) -> int:
        objp = np.zeros((self.board_size[0] * self.board_size[1], 3), np.float32)
        objp[:, :2] = np.mgrid[0 : self.board_size[0], 0 : self.board_size[1]].T.reshape(-1, 2)
        objp *= self.square_size

        found = 0
        for image_path in iter_images(image_dir):
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            ok, corners = cv2.findChessboardCorners(gray, self.board_size)
            if not ok:
                continue

            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            self.obj_points.append(objp.copy())
            self.img_points.append(corners)
            self.image_size = (gray.shape[1], gray.shape[0])
            found += 1
        return found

    def calibrate(self) -> tuple[np.ndarray, np.ndarray, float]:
        if self.image_size is None or not self.obj_points:
            raise ValueError("no calibration corners were loaded")

        error, K, dist, _, _ = cv2.calibrateCamera(
            self.obj_points,
            self.img_points,
            self.image_size,
            None,
            None,
        )
        self.K = K
        self.dist_coeffs = dist.reshape(-1)
        self.reprojection_error = float(error)
        return self.K, self.dist_coeffs, self.reprojection_error

    def save_params(self, output_path: str):
        if self.K is None or self.dist_coeffs is None:
            self.calibrate()

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "intrinsics": {
                "fx": float(self.K[0, 0]),
                "fy": float(self.K[1, 1]),
                "cx": float(self.K[0, 2]),
                "cy": float(self.K[1, 2]),
                "width": int(self.image_size[0]),
                "height": int(self.image_size[1]),
            },
            "distortion": {
                "k1": float(self.dist_coeffs[0]) if len(self.dist_coeffs) > 0 else 0.0,
                "k2": float(self.dist_coeffs[1]) if len(self.dist_coeffs) > 1 else 0.0,
                "p1": float(self.dist_coeffs[2]) if len(self.dist_coeffs) > 2 else 0.0,
                "p2": float(self.dist_coeffs[3]) if len(self.dist_coeffs) > 3 else 0.0,
                "k3": float(self.dist_coeffs[4]) if len(self.dist_coeffs) > 4 else 0.0,
            },
            "reprojection_error": float(self.reprojection_error),
        }
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, sort_keys=False)

    def compare_with_ground_truth(self, gt_config_path: str = "configs/camera_params.yaml") -> dict:
        if self.K is None:
            self.calibrate()

        with open(gt_config_path, encoding="utf-8") as f:
            gt = yaml.safe_load(f)

        intrinsics = gt["intrinsics"]
        return {
            "fx_error": abs(float(self.K[0, 0]) - float(intrinsics["fx"])),
            "fy_error": abs(float(self.K[1, 1]) - float(intrinsics["fy"])),
            "cx_error": abs(float(self.K[0, 2]) - float(intrinsics["cx"])),
            "cy_error": abs(float(self.K[1, 2]) - float(intrinsics["cy"])),
        }


def iter_images(image_dir: str):
    root = Path(image_dir)
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        yield from sorted(root.glob(ext))
