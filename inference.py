import numpy as np
from prepare import prepare_record, add_image_features
from transformers import CLIPModel, CLIPProcessor

def predict(x, random_forest, pca, images=None, clip_model=None, clip_proc=None):
    if not clip_model or not clip_proc:
        device = "cpu"  
        name = "openai/clip-vit-base-patch32"
        clip_model = CLIPModel.from_pretrained(name).half().to(device).eval()
        clip_proc = CLIPProcessor.from_pretrained(name)

    row = prepare_record(x)
    row = add_image_features(row, images, pca, clip_model, clip_proc)
    row = row[random_forest.feature_names_in_]
    
    return np.expm1(random_forest.predict(row))[0]