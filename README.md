# Simple AI Image Caption Generator

This is a minimal, ready-to-run project that uses a pre-trained BLIP model from HuggingFace to generate captions for images.

## Contents
- `app.py` - Main Python script. Usage: `python app.py [image_path]`
- `sample.jpg` - A sample image included for quick testing.
- `requirements.txt` - Python dependencies.

## Setup (local)
1. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate   # macOS / Linux
   venv\Scripts\activate    # Windows
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app with the included sample image:
   ```bash
   python app.py sample.jpg
   ```

On the first run the model weights will be downloaded from HuggingFace (internet required). If you prefer a smaller or different model, replace the model names in `app.py`.

## Notes
- This project focuses on simplicity and clarity. The `generate_caption` function is self-contained.
- If you hit GPU/CPU issues, install a suitable `torch` wheel for your platform (see PyTorch website).
