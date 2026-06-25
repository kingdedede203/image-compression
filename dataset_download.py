import os

import kagglehub

imagenet_256_path = kagglehub.dataset_download("dimensi0n/imagenet-256")
kodak_path = kagglehub.dataset_download("sherylmehta/kodak-dataset")
valid_imagetnet_paths_path = os.path.join(
    kagglehub.dataset_download("kingdedede203/valid-imagenet-paths"),
    "valid_imagenet_paths.json",
)

with open(".env", "w") as f:
    f.write(f"IMAGENET_256_DATASET_DIRECTORY={imagenet_256_path}\n")
    f.write(f"KODAK_DATASET_DIRECTORY={kodak_path}\n")
    f.write(f"VALID_IMAGENET_PATHS_PATH={valid_imagetnet_paths_path}\n")
