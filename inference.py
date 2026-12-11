import numpy as np
from prepare import prepare_record, add_image_features
from transformers import CLIPModel, CLIPProcessor

def predict(x, random_forest, pca, clip_model=None, clip_proc=None):
    if not clip_model or not clip_proc:
        device = "cpu"  
        name = "openai/clip-vit-base-patch32"
        model = CLIPModel.from_pretrained(name).half().to(device).eval()
        proc = CLIPProcessor.from_pretrained(name)

    row = prepare_record(x)
    row = add_image_features(row, None, pca, model, proc)
    row = row[random_forest.feature_names_in_]
    
    return np.expm1(random_forest.predict(row))[0]