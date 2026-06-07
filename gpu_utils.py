from typing import Dict, Optional

import torch


def gpu_available() -> bool:
    return torch.cuda.is_available()


def get_gpu_info() -> Dict[str, Optional[str]]:
    if not gpu_available():
        return {
            "available": False,
            "name": None,
            "vram_gb": None,
            "device_count": 0,
        }

    device_count = torch.cuda.device_count()
    device_name = torch.cuda.get_device_name(0) if device_count > 0 else None

    try:
        vram_total = torch.cuda.get_device_properties(0).total_memory
        vram_gb = round(vram_total / (1024 ** 3), 2)
    except Exception:
        vram_gb = None

    return {
        "available": True,
        "name": device_name,
        "vram_gb": vram_gb,
        "device_count": device_count,
    }


def recommended_batch_size(model_type: str = "embedding") -> int:
    info = get_gpu_info()

    if not info["available"]:
        return 16

    vram = info.get("vram_gb")

    if vram is not None:
        if vram >= 16:
            return 256
        elif vram >= 8:
            return 128
        elif vram >= 4:
            return 64
        else:
            return 32

    return 64
