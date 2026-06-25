import json
from pathlib import Path

from PIL import Image, ImageStat
from tqdm import tqdm


def filter_image(saturation_threshold):
    def inner(image_path):
        try:
            image = Image.open(image_path).convert("HSV")
            _, s, _ = image.split()
            mean_saturation = ImageStat.Stat(s).mean[0]
            return mean_saturation <= saturation_threshold
        except Exception:
            return False

    return inner


root_directory = Path("./imagenet")
is_valid = filter_image(200)
valid_paths = []

for img_path in tqdm(list(root_directory.rglob("*.jpg"))):
    if is_valid(img_path):
        valid_paths.append(str(img_path))

with open("valid_imagenet_paths.json", "w") as f:
    json.dump(valid_paths, f)
