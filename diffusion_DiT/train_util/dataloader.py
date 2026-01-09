import os
import re
import glob
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def _extract_frame_id(path: str) -> int:
    # frame123.pt / frame123.npy -> 123
    m = re.search(r"frame(\d+)\.(pt|npy)$", os.path.basename(path))
    if m is None:
        raise ValueError(f"Bad filename: {path}")
    return int(m.group(1))


class DeepRiskDataset(Dataset):
    """
    Loads:
      inputs: ../inputs/frame{k}.pt
      labels: ../risk/frame{k}.npy

    Returns:
      inputs_dict: {
        'united_corners': (300,7,5,2) float32
        'speed': (300,) float32
        'agent_valid': (300,) bool
        (optional) 'orig_idx': (300,) int64
        (optional) 'meta': dict
        (optional) 'frame_id': int
      }
      target_dict: {
        'risk_map': (1,H,W) float32   # channel-first
      }
    """
    def __init__(
        self,
        inputs_dir: str = "../inputs",
        risk_dir: str = "../risk",
        strict_pairing: bool = True,
        risk_clip: Optional[Tuple[float, float]] = (0.0, 1.0),
        risk_log_transform: bool = False,
        return_meta: bool = False,
    ):
        super().__init__()
        self.inputs_dir = inputs_dir
        self.risk_dir = risk_dir
        self.strict_pairing = strict_pairing
        self.risk_clip = risk_clip
        self.risk_log_transform = risk_log_transform
        self.return_meta = return_meta

        pt_paths = sorted(glob.glob(os.path.join(inputs_dir, "frame*.pt")))
        npy_paths = sorted(glob.glob(os.path.join(risk_dir, "frame*.npy")))

        if len(pt_paths) == 0:
            raise FileNotFoundError(f"No .pt found in {inputs_dir}")
        if len(npy_paths) == 0:
            raise FileNotFoundError(f"No .npy found in {risk_dir}")

        pt_ids = { _extract_frame_id(p): p for p in pt_paths }
        npy_ids = { _extract_frame_id(p): p for p in npy_paths }

        common_ids = sorted(set(pt_ids.keys()) & set(npy_ids.keys()))
        if strict_pairing:
            missing_pt = sorted(set(npy_ids.keys()) - set(pt_ids.keys()))
            missing_npy = sorted(set(pt_ids.keys()) - set(npy_ids.keys()))
            if missing_pt:
                raise FileNotFoundError(f"Missing inputs .pt for frames: {missing_pt[:20]} ...")
            if missing_npy:
                raise FileNotFoundError(f"Missing risk .npy for frames: {missing_npy[:20]} ...")

        self.frame_ids = common_ids
        self.pt_map = pt_ids
        self.npy_map = npy_ids

    def __len__(self) -> int:
        return len(self.frame_ids)

    def _load_inputs(self, frame_id: int) -> Dict[str, Any]:
        data = torch.load(self.pt_map[frame_id], map_location="cpu")
        # Expect dict-like
        united = data["united_corners"].to(torch.float32)     # (300,7,5,2)
        speed = data["speed"].to(torch.float32)               # (300,)
        agent_valid = data["agent_valid"].to(torch.bool)      # (300,)

        # basic sanity
        if united.shape != (300, 1, 5, 2):
            raise ValueError(f"frame{frame_id}: united_corners shape {tuple(united.shape)} != (300,1,5,2)")
        if speed.shape != (300,):
            raise ValueError(f"frame{frame_id}: speed shape {tuple(speed.shape)} != (300,)")
        if agent_valid.shape != (300,):
            raise ValueError(f"frame{frame_id}: agent_valid shape {tuple(agent_valid.shape)} != (300,)")

        out = {
            "united_corners": united,
            "speed": speed,
            "agent_valid": agent_valid,
            "frame_id": torch.tensor(frame_id, dtype=torch.int64),
        }

        # optional fields
        if "orig_idx" in data:
            out["orig_idx"] = data["orig_idx"].to(torch.int64)
        if self.return_meta and "meta" in data:
            # meta is python dict; keep as-is (collate will keep it in a list)
            out["meta"] = data["meta"]

        return out

    def _load_risk(self, frame_id: int) -> torch.Tensor:
        risk = np.load(self.npy_map[frame_id]).astype(np.float32)  # (H,W)
        if risk.ndim != 2:
            raise ValueError(f"frame{frame_id}: risk_map must be 2D (H,W), got {risk.shape}")

        # optional transforms
        if self.risk_clip is not None:
            lo, hi = self.risk_clip
            risk = np.clip(risk, lo, hi)
        if self.risk_log_transform:
            # avoid log(0)
            risk = np.log1p(risk)

        risk_t = torch.from_numpy(risk).unsqueeze(0)  # (1,H,W)
        return risk_t

    def __getitem__(self, idx: int):
        frame_id = self.frame_ids[idx]
        inputs = self._load_inputs(frame_id)
        risk_map = self._load_risk(frame_id)
        target = {"risk_map": risk_map, "frame_id": inputs["frame_id"]}
        return inputs, target


def deeprisk_collate(batch: List[Tuple[Dict[str, Any], Dict[str, Any]]]):
    """
    batch: list of (inputs_dict, target_dict)
    Stack tensor fields; keep meta as list if present.
    """
    inputs_list, targets_list = zip(*batch)

    def stack_if_tensor(key: str):
        vals = [d[key] for d in inputs_list if key in d]
        if len(vals) == 0:
            return None
        if torch.is_tensor(vals[0]):
            return torch.stack(vals, dim=0)
        return vals  # non-tensor -> list

    inputs = {}
    # required
    inputs["united_corners"] = torch.stack([d["united_corners"] for d in inputs_list], dim=0)  # (B,300,7,5,2)
    inputs["speed"] = torch.stack([d["speed"] for d in inputs_list], dim=0)                    # (B,300)
    inputs["agent_valid"] = torch.stack([d["agent_valid"] for d in inputs_list], dim=0)        # (B,300)
    inputs["frame_id"] = torch.stack([d["frame_id"] for d in inputs_list], dim=0)              # (B,)

    # optional
    if "orig_idx" in inputs_list[0]:
        inputs["orig_idx"] = torch.stack([d["orig_idx"] for d in inputs_list], dim=0)          # (B,300)
    if "meta" in inputs_list[0]:
        inputs["meta"] = [d.get("meta", None) for d in inputs_list]  # list[dict]

    targets = {
        "risk_map": torch.stack([t["risk_map"] for t in targets_list], dim=0),  # (B,1,H,W)
        "frame_id": torch.stack([t["frame_id"] for t in targets_list], dim=0),  # (B,)
    }
    return inputs, targets


def build_dataloader(
    inputs_dir: str = "./inputs",
    risk_dir: str = "./risk",
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = True,
    risk_clip: Optional[Tuple[float, float]] = (0.0, 1.0),
):
    ds = DeepRiskDataset(
        inputs_dir=inputs_dir,
        risk_dir=risk_dir,
        strict_pairing=True,
        risk_clip=risk_clip,
        risk_log_transform=False,
        return_meta=False,
    )
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=deeprisk_collate,
    )
    return ds, dl

