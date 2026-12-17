"""Vaizdų įterpimų išskyrimas ir kešavimas (CLIP, SigLIP, DINOv2)."""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from ml.config import DATA_DIR, DEFAULT_EMB_DIR, ENCODER_SPECS, MAX_IMGS_PER_PROPERTY


def get_device(prefer_cuda: bool = True) -> str:
    """Grąžina tinkamą skaičiavimo įrenginį."""
    if prefer_cuda and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_vision_encoder(encoder_key: str = "clip-vit-b32", device: Optional[str] = None):
    """Užkrauna vaizdų koduotoją (FP16 tik GPU aplinkoje, FP32 CPU aplinkoje)."""
    if encoder_key not in ENCODER_SPECS:
        raise ValueError(
            f"Nežinomas koduotojas '{encoder_key}'. Galimi: {list(ENCODER_SPECS.keys())}"
        )

    spec = ENCODER_SPECS[encoder_key]
    hf_name = spec["hf_name"]
    kind = spec["kind"]
    device = device or get_device()
    use_fp16 = device.startswith("cuda")

    if kind == "clip":
        from transformers import CLIPModel, CLIPProcessor

        model = CLIPModel.from_pretrained(hf_name)
        processor = CLIPProcessor.from_pretrained(hf_name)
    elif kind == "siglip":
        from transformers import AutoModel, AutoProcessor

        model = AutoModel.from_pretrained(hf_name)
        processor = AutoProcessor.from_pretrained(hf_name)
    elif kind == "dinov2":
        from transformers import AutoImageProcessor, AutoModel

        model = AutoModel.from_pretrained(hf_name)
        processor = AutoImageProcessor.from_pretrained(hf_name)
    else:
        raise ValueError(f"Nepalaikomas koduotojo tipas: {kind}")

    model = model.half() if use_fp16 else model.float()
    model = model.to(device).eval()
    return model, processor


def _forward_vision_features(model, pixel_values: torch.Tensor, kind: str) -> torch.Tensor:
    """Išskiria vaizdo požymių vektorius nepriklausomai nuo modelio architektūros."""
    if kind in ("clip", "siglip"):
        feats = model.get_image_features(pixel_values=pixel_values)
        if not torch.is_tensor(feats):
            feats = feats.pooler_output
    elif kind == "dinov2":
        out = model(pixel_values=pixel_values)
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            feats = out.pooler_output
        else:
            feats = out.last_hidden_state[:, 0]
    else:
        raise ValueError(f"Nepalaikomas koduotojo tipas: {kind}")
    return F.normalize(feats.float(), dim=-1)


def extract_embeddings_for_images(
    images,
    model,
    processor,
    encoder_key: str = "clip-vit-b32",
    max_imgs: int = MAX_IMGS_PER_PROPERTY,
) -> Optional[np.ndarray]:
    """Išskiria (K, D) L2-normalizuotus įterpimus pateiktoms PIL/numpy nuotraukoms."""
    if not images:
        return None
    pil_imgs = []
    for img in images[:max_imgs]:
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
        pil_imgs.append(img.convert("RGB"))
    if not pil_imgs:
        return None

    param = next(model.parameters())
    device = param.device
    dtype = param.dtype

    # Saugiklis: jei modelis CPU įrenginyje netyčia buvo FP16, perjungiame į FP32
    if device.type == "cpu" and dtype == torch.float16:
        model.float()
        dtype = torch.float32

    inputs = processor(images=pil_imgs, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device=device, dtype=dtype)
    kind = ENCODER_SPECS[encoder_key]["kind"]

    with torch.no_grad():
        feats = _forward_vision_features(model, pixel_values, kind)
    return feats.cpu().numpy().astype(np.float32)


def cache_paths(emb_dir: Path, encoder_key: str) -> tuple[Path, Path, Path]:
    """Grąžina kešuotų įterpimų failų kelius konkrečiam koduotojui."""
    emb_dir = Path(emb_dir)
    return (
        emb_dir / f"{encoder_key}_embs.npy",
        emb_dir / f"{encoder_key}_valid.npy",
        emb_dir / f"{encoder_key}_img_df.csv",
    )


def load_cached_embeddings(
    emb_dir: Optional[Path] = None,
    encoder_key: str = "clip-vit-b32",
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Įkelia kešuotus įterpimus (taip pat palaiko senąjį data/img_embs.npy formatą)."""
    emb_dir = Path(emb_dir) if emb_dir is not None else DEFAULT_EMB_DIR
    p_embs, p_valid, p_df = cache_paths(emb_dir, encoder_key)

    if p_embs.exists() and p_valid.exists() and p_df.exists():
        return (
            np.load(p_embs),
            np.load(p_valid),
            pd.read_csv(p_df, dtype={"Reference": str}),
        )

    # Suderinamumas su jau esančiu CLIP kešu data/ aplanke
    if encoder_key == "clip-vit-b32":
        for legacy_dir in (emb_dir, DATA_DIR):
            le = legacy_dir / "img_embs.npy"
            lv = legacy_dir / "img_valid.npy"
            ld = legacy_dir / "img_df.csv"
            if le.exists() and lv.exists() and ld.exists():
                return (
                    np.load(le),
                    np.load(lv),
                    pd.read_csv(ld, dtype={"Reference": str}),
                )

    raise FileNotFoundError(
        f"Nerasti kešuoti '{encoder_key}' įterpimai aplanke {emb_dir}. "
        f"Pirmiausia paleiskite: python extract_embeddings.py --encoder {encoder_key}"
    )


class PropertyEmbeddingStore:
    """Laiko tiek vidurkintus (N, D), tiek individualius (K, D) kiekvieno objekto įterpimus."""

    def __init__(self, embs: np.ndarray, valid: np.ndarray, img_df: pd.DataFrame):
        valid_mask = np.asarray(valid, dtype=bool)
        valid_embs = np.asarray(embs[valid_mask], dtype=np.float32)
        valid_refs = img_df.loc[valid_mask, "Reference"].astype(str).values

        self.embed_dim = int(valid_embs.shape[1])

        # Vidurkintas vektorius vienam objektui (medžiams / tiesinei regresijai)
        emb_frame = pd.DataFrame(valid_embs, index=valid_refs)
        self.mean_emb = emb_frame.groupby(level=0).mean().astype(np.float32)

        # Individualių nuotraukų sąrašas vienam objektui (dėmesio telkimui NN tinkle)
        order = np.argsort(valid_refs, kind="mergesort")
        sorted_refs = valid_refs[order]
        sorted_embs = valid_embs[order]
        unique_refs, start_idx = np.unique(sorted_refs, return_index=True)
        splits = np.split(sorted_embs, start_idx[1:])
        self.per_image: dict[str, np.ndarray] = dict(zip(unique_refs, splits))

    def has_images_mask(self, references: pd.Series) -> np.ndarray:
        ref_set = set(self.per_image.keys())
        return np.array([1 if str(r) in ref_set else 0 for r in references], dtype=np.int32)

    def get_bags(self, references: pd.Series) -> list[Optional[np.ndarray]]:
        """Grąžina kiekvieno objekto (K, D) masyvą arba None, jei nuotraukų nėra."""
        return [self.per_image.get(str(r), None) for r in references]
