import cv2
import numpy as np


class Undistorter:
    def __init__(self, K: np.ndarray, dist_coeffs: np.ndarray):
        self.K = K
        self.dist_coeffs = dist_coeffs
        self._map1 = None
        self._map2 = None
        self._image_shape = None

    def undistort(self, image: np.ndarray) -> np.ndarray:
        return cv2.undistort(image, self.K, self.dist_coeffs)

    def undistort_fast(self, image: np.ndarray) -> np.ndarray:
        image_shape = image.shape[:2]
        if self._map1 is None or self._image_shape != image_shape:
            height, width = image_shape
            self._map1, self._map2 = cv2.initUndistortRectifyMap(
                self.K,
                self.dist_coeffs,
                None,
                self.K,
                (width, height),
                cv2.CV_32FC1,
            )
            self._image_shape = image_shape
        return cv2.remap(image, self._map1, self._map2, cv2.INTER_LINEAR)
