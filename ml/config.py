"""Bendri projekto keliai, konstantos ir koduotojų konfigūracija."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

DEFAULT_TRAIN_CSV = ROOT_DIR / "training_data.csv"
DEFAULT_TEST_CSV = ROOT_DIR / "testing_data.csv"
DEFAULT_RAW_CSV = ROOT_DIR / "properties.csv"
DEFAULT_EMB_DIR = DATA_DIR / "embeddings"

# Galimi vaizdų aplankų keliai (lokaliai ir Kaggle aplinkoje)
DEFAULT_IMG_ROOT_CANDIDATES = [
    DATA_DIR / "images" / "images",
    DATA_DIR / "images",
    ROOT_DIR / "images",
]

RANDOM_STATE = 0
N_SPLITS = 5
MAX_IMGS_PER_PROPERTY = 10
DEFAULT_PCA_COMPONENTS = 16

# Tolydieji požymiai, kuriems taikomas standartizavimas (dvejetainiai stulpeliai paliekami 0/1)
CONTINUOUS_COLS = [
    "Bedrooms",
    "Bathrooms",
    "Indoor surface area",
    "Outdoor surface area",
]

NON_FEATURE_COLS = {"Price", "logPrice", "Reference", "has_images"}

# Palaikomi iš anksto apmokyti vaizdų koduotojai
ENCODER_SPECS = {
    "clip-vit-b32": {
        "hf_name": "openai/clip-vit-base-patch32",
        "kind": "clip",
        "display_name": "CLIP ViT-B/32",
    },
    "siglip-base": {
        "hf_name": "google/siglip-base-patch16-224",
        "kind": "siglip",
        "display_name": "SigLIP Base-16",
    },
    "dinov2-base": {
        "hf_name": "facebook/dinov2-base",
        "kind": "dinov2",
        "display_name": "DINOv2 Base",
    },
}


def resolve_img_root(img_root=None) -> Path:
    """Randa egzistuojantį nuotraukų katalogą."""
    if img_root is not None:
        return Path(img_root)
    for candidate in DEFAULT_IMG_ROOT_CANDIDATES:
        if candidate.is_dir():
            return candidate
    return DEFAULT_IMG_ROOT_CANDIDATES[0]
