from pathlib import Path
import random
import shutil
import time

# ============================================================
# SETTINGS
# ============================================================

DATASET = Path(
    r"C:\Users\u117134\Desktop\Data_preprocessing\Split_Data"
)

VAL_SPLIT = 0.20

# ============================================================
# OUTPUT FOLDERS
# ============================================================

TRAIN_IMAGES = DATASET / "images" / "train"
VAL_IMAGES = DATASET / "images" / "val"

TRAIN_LABELS = DATASET / "labels" / "train"
VAL_LABELS = DATASET / "labels" / "val"

# ============================================================
# CREATE OUTPUT FOLDERS
# ============================================================

for folder in [
    TRAIN_IMAGES,
    VAL_IMAGES,
    TRAIN_LABELS,
    VAL_LABELS,
]:
    if folder.exists():
        shutil.rmtree(folder)

for folder in [
    TRAIN_IMAGES,
    VAL_IMAGES,
    TRAIN_LABELS,
    VAL_LABELS,
]:
    folder.mkdir(parents=True, exist_ok=True)

# ============================================================
# FIND DATA
# ============================================================

samples = []

for image_file in DATASET.glob("*.png"):

    label_file = DATASET / f"{image_file.stem}.txt"

    if label_file.exists():
        samples.append(image_file.stem)

print("Samples found:", len(samples))

# ============================================================
# FULL RANDOMIZATION
# ============================================================

random.seed(time.time_ns())

random.shuffle(samples)

# ============================================================
# RENAME EVERYTHING RANDOMLY
# ============================================================

renamed_samples = []

for idx, stem in enumerate(samples):

    old_img = DATASET / f"{stem}.png"
    old_lbl = DATASET / f"{stem}.txt"

    new_stem = f"sample_{idx:06d}"

    new_img = DATASET / f"{new_stem}.png"
    new_lbl = DATASET / f"{new_stem}.txt"

    shutil.move(str(old_img), str(new_img))
    shutil.move(str(old_lbl), str(new_lbl))

    renamed_samples.append(new_stem)

print("Files renamed randomly.")

# ============================================================
# SHUFFLE AGAIN
# ============================================================

random.shuffle(renamed_samples)

# ============================================================
# TRAIN / VAL SPLIT
# ============================================================

split_idx = int(
    len(renamed_samples) * (1 - VAL_SPLIT)
)

train_set = renamed_samples[:split_idx]
val_set = renamed_samples[split_idx:]

print("Train:", len(train_set))
print("Val:", len(val_set))

# ============================================================
# MOVE TRAIN
# ============================================================

for stem in train_set:

    shutil.move(
        str(DATASET / f"{stem}.png"),
        str(TRAIN_IMAGES / f"{stem}.png")
    )

    shutil.move(
        str(DATASET / f"{stem}.txt"),
        str(TRAIN_LABELS / f"{stem}.txt")
    )

# ============================================================
# MOVE VAL
# ============================================================

for stem in val_set:

    shutil.move(
        str(DATASET / f"{stem}.png"),
        str(VAL_IMAGES / f"{stem}.png")
    )

    shutil.move(
        str(DATASET / f"{stem}.txt"),
        str(VAL_LABELS / f"{stem}.txt")
    )

# ============================================================
# DATA.YAML
# ============================================================

yaml_text = f"""
path: {DATASET.as_posix()}

train: images/train
val: images/val

names:
  0: Rectangle
  1: Rectangle_concave
  2: circle
  3: circle_full
"""

with open(
    DATASET / "data.yaml",
    "w",
    encoding="utf-8"
) as f:
    f.write(yaml_text.strip())

# ============================================================
# SUMMARY
# ============================================================

print()
print("Train Images:",
      len(list(TRAIN_IMAGES.glob("*.png"))))

print("Train Labels:",
      len(list(TRAIN_LABELS.glob("*.txt"))))

print("Val Images:",
      len(list(VAL_IMAGES.glob("*.png"))))

print("Val Labels:",
      len(list(VAL_LABELS.glob("*.txt"))))

print()
print("DONE")