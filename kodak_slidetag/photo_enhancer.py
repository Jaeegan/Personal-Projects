import os

import cv2
import numpy as np
from PIL import Image, ImageFilter
from pillow_heif import register_heif_opener

register_heif_opener()

def portrait_enhance(img_pil):
    img_np = np.array(img_pil)

    # 1. Convert to LAB so we only enhance structure/detail without distorting skin colors
    lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    # 2. Gentle CLAHE (1.2 instead of 1.8) brings out eyes, lashes, and hair without magnifying skin pores
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    l = clahe.apply(l)

    # 3. Slightly compress very bright highlights so foreheads/cheeks keep warm pigment instead of turning pure white
    l = np.clip(l * 0.96, 0, 255).astype(np.uint8)

    # 4. Add a tiny touch of warmth (+2 on the 'b' yellow-blue axis) so skin doesn't look washed out on E-Ink
    b = np.clip(b.astype(np.int16) + 2, 0, 255).astype(np.uint8)

    merged = cv2.merge((l, a, b))
    return Image.fromarray(cv2.cvtColor(merged, cv2.COLOR_LAB2RGB))

def stepped_resize_to_240(img_pil):
    # Halve step-by-step to keep eyelashes, glasses, and hair strands crisp
    w, h = img_pil.size
    while w > 480:
        w //= 2
        h //= 2
        img_pil = img_pil.resize((w, h), Image.Resampling.LANCZOS)
    return img_pil.resize((240, 240), Image.Resampling.LANCZOS)

input_folder = "input"
output_folder = "output"
os.makedirs(output_folder, exist_ok=True)

for filename in os.listdir(input_folder):
    if filename.lower().endswith((".jpg", ".jpeg", ".png", ".heic")):
        img_path = os.path.join(input_folder, filename)
        img = Image.open(img_path).convert("RGB")

        # Enhance facial features & protect skin highlights
        img = portrait_enhance(img)

        # Stepped downscale to 240x240
        img = stepped_resize_to_240(img)

        # Threshold=5 sharpens strong edges (eyes, lips, collar) while leaving smooth skin untouched
        img = img.filter(ImageFilter.UnsharpMask(radius=0.45, percent=125, threshold=5))

        out_name = os.path.splitext(filename)[0] + ".png"
        img.save(os.path.join(output_folder, out_name), format="PNG")
        print(f"Saved portrait: {out_name}")
