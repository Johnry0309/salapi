from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .model import CURRENCY_CLASSES


class CurrencyDataset(Dataset):
    """
    Expects images organized under `root_dir`, e.g.:
      data/raw/genuine_100_paper/img_001.jpg
      data/raw/counterfeit_100_paper/fake_001.jpg

    Folder naming convention:
      - Prefix `genuine_` or `counterfeit_` sets `is_genuine` (1 vs 0).
      - Remaining folder name is matched against CURRENCY_CLASSES.
    Optional `annotations_map`:
      maps relative/filename -> normalized [cx, cy, w, h] in [0, 1].
      Defaults to centered box [0.5, 0.5, 0.7, 0.7] if no box file is given.
    """

    def __init__(
        self,
        root_dir: Path,
        img_size: int = 224,
        augment: bool = False,
        class_to_idx: Optional[Dict[str, int]] = None,
        annotations_map: Optional[Dict[str, List[float]]] = None,
    ):
        self.root_dir = Path(root_dir)
        self.img_size = img_size
        self.augment = augment
        self.class_to_idx = class_to_idx or {c: i for i, c in enumerate(CURRENCY_CLASSES)}
        self.annotations_map = annotations_map or {}
        self.samples: List[Tuple[Path, int, int, List[float]]] = []

        self._scan_samples()

    def _parse_folder_label(self, folder_name: str) -> Optional[Tuple[int, int]]:
        lower = folder_name.lower()
        if lower.startswith("genuine_"):
            is_genuine = 1
            cls_name = folder_name[len("genuine_") :]
        elif lower.startswith("counterfeit_"):
            is_genuine = 0
            cls_name = folder_name[len("counterfeit_") :]
        else:
            return None

        if cls_name not in self.class_to_idx:
            return None
        return self.class_to_idx[cls_name], is_genuine

    def _scan_samples(self) -> None:
        if not self.root_dir.exists():
            return

        exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        for folder in sorted(self.root_dir.iterdir()):
            if not folder.is_dir():
                continue
            parsed = self._parse_folder_label(folder.name)
            if parsed is None:
                continue
            cls_idx, is_genuine = parsed

            for img_path in sorted(folder.iterdir()):
                if img_path.suffix.lower() not in exts:
                    continue
                box = self.annotations_map.get(img_path.name, [0.5, 0.5, 0.7, 0.7])
                self.samples.append((img_path, cls_idx, is_genuine, box))

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_augmentations(self, img_bgr: np.ndarray, box: List[float]) -> Tuple[np.ndarray, List[float]]:
        cx, cy, w, h = box
        out = img_bgr.copy()

        # Lighting / brightness & contrast variation
        alpha = np.random.uniform(0.7, 1.3)   # contrast
        beta = np.random.uniform(-25, 25)     # brightness
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # Random rotation (-25 to +25 degrees)
        angle = np.random.uniform(-25.0, 25.0)
        ih, iw = out.shape[:2]
        mat = cv2.getRotationMatrix2D((iw / 2.0, ih / 2.0), angle, 1.0)
        out = cv2.warpAffine(out, mat, (iw, ih), borderMode=cv2.BORDER_REFLECT_101)

        # Horizontal flip (keeps normalized center/size reasonable for general orientation)
        if np.random.rand() < 0.5:
            out = cv2.flip(out, 1)
            cx = 1.0 - cx

        return out, [cx, cy, w, h]

    def __getitem__(self, idx: int):
        img_path, cls_idx, is_genuine, box = self.samples[idx]
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")

        cur_box = list(box)
        if self.augment:
            img_bgr, cur_box = self._apply_augmentations(img_bgr, cur_box)

        resized = cv2.resize(img_bgr, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(np.transpose(rgb, (2, 0, 1)))

        return (
            tensor,
            torch.tensor(cur_box, dtype=torch.float32),
            torch.tensor(cls_idx, dtype=torch.long),
            torch.tensor(is_genuine, dtype=torch.long),
        )