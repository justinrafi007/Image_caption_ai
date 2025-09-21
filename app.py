from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch
import sys

def generate_caption(image_path: str):
    # Loads the BLIP image-captioning model and processor.
    # Note: the first run will download the model weights (internet required).
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

    # Load and prepare image
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")

    # Generate caption (with beam search / default settings)
    out = model.generate(**inputs, max_length=50, num_beams=5)
    caption = processor.decode(out[0], skip_special_tokens=True)
    return caption

if __name__ == '__main__':
    img_path = "sample.jpg"
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    try:
        caption = generate_caption(img_path)
        print("🖼️ Caption:", caption)
    except Exception as e:
        print("Error:", e)
        print("\nIf this is the first run, the model weights will be downloaded automatically (internet required).")
        print("Make sure you have 'transformers' and 'torch' installed. See README for details.")
