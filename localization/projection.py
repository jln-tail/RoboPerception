import numpy as np
import yaml


class PixelTo3D:
    def __init__(self, camera_config_path: str):
        with open(camera_config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)

        intrinsics = config["intrinsics"]
        self.fx = intrinsics["fx"]
        self.fy = intrinsics["fy"]
        self.cx = intrinsics["cx"]
        self.cy = intrinsics["cy"]
        self.depth_scale = config["depth_scale"]
        self.width = intrinsics.get("width")
        self.height = intrinsics.get("height")

        self.K = np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
        )

    def unproject(self, u: float, v: float, depth_raw: float) -> np.ndarray:
        z = depth_raw * self.depth_scale
        if z <= 0.0:
            return np.full(3, np.nan)

        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy
        return np.array([x, y, z])

    def unproject_mask(self, depth_map: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if depth_map.shape[:2] != mask.shape[:2]:
            raise ValueError("depth_map and mask must have the same height and width")

        vs, us = np.where(mask)
        if len(us) == 0:
            return np.empty((0, 3))

        depths = depth_map[vs, us] * self.depth_scale
        valid = depths > 0.0
        if not np.any(valid):
            return np.empty((0, 3))

        us = us[valid]
        vs = vs[valid]
        depths = depths[valid]

        x = (us - self.cx) * depths / self.fx
        y = (vs - self.cy) * depths / self.fy
        return np.stack([x, y, depths], axis=-1)

    def get_visible_center_3d(self, depth_map: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if depth_map.shape[:2] != mask.shape[:2]:
            return np.full(3, np.nan)

        points = self.unproject_mask(depth_map, mask)
        if len(points) == 0:
            return np.full(3, np.nan)
        return np.median(points, axis=0)

    def get_object_center_3d(self, depth_map: np.ndarray, bbox: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = np.asarray(bbox).reshape(-1)[:4]
        height, width = depth_map.shape[:2]

        if x2 <= x1 or y2 <= y1:
            return np.full(3, np.nan)
        if x2 <= 0.0 or y2 <= 0.0 or x1 >= width or y1 >= height:
            return np.full(3, np.nan)

        x1 = max(0.0, min(x1, width - 1.0))
        x2 = max(0.0, min(x2, width - 1.0))
        y1 = max(0.0, min(y1, height - 1.0))
        y2 = max(0.0, min(y2, height - 1.0))

        u = int(round((x1 + x2) * 0.5))
        v = int(round((y1 + y2) * 0.5))
        depth_raw = np.asarray(depth_map[v, u]).reshape(-1)[0]
        return self.unproject(u, v, depth_raw)
