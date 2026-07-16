from pathlib import Path
import json
import math
import random
import shutil
import time
import numpy as np
from PIL import Image
from PIL import Image, ImageEnhance
import shutil

# ============================================================
# ROTATION SETTINGS
# ============================================================

ROTATION_ANGLES = [
    90,
    180,
    270,
]
# ============================================================
# PATHS
# ============================================================

EXPANDED_IMAGES_DIR = Path(
    r"C:\Users\u117134\Desktop\Data_preprocessing\images"
)

LABEL_STUDIO_JSON = Path(
    r"C:\Users\u117134\Desktop\Data_preprocessing\project-4.json"
)

OUTPUT_DATASET = Path(
    r"C:\Users\u117134\Desktop\Data_preprocessing\Split_Data"
)

# ============================================================
# CLASSES
# ============================================================

CLASS_MAP = {
    "Rectangle": 1,
    "Rectangle_concave": 2,
    "circle": 3,
    "circle_full": 4,
}

# ============================================================
# SETTINGS
# ============================================================

VAL_SPLIT = 0.20
RANDOM_SEED = 2

ELLIPSE_POINTS = 40

# If ellipse center is shifted:
# "center" or "top_left"
ELLIPSE_XY_MODE = "center"

# ============================================================
# FOLDERS
# ============================================================

TRAIN_IMAGES = OUTPUT_DATASET / "images" / "train"
VAL_IMAGES = OUTPUT_DATASET / "images" / "val"

TRAIN_LABELS = OUTPUT_DATASET / "labels" / "train"
VAL_LABELS = OUTPUT_DATASET / "labels" / "val"


for folder in [
    TRAIN_IMAGES,
    VAL_IMAGES,
    TRAIN_LABELS,
    VAL_LABELS,
]:
    if folder.exists():
        shutil.rmtree(folder)

# ============================================================
# CREATE FRESH FOLDERS
# ============================================================

for p in [
    TRAIN_IMAGES,
    VAL_IMAGES,
    TRAIN_LABELS,
    VAL_LABELS,
]:
    p.mkdir(parents=True, exist_ok=True)

for p in [
    TRAIN_IMAGES,
    VAL_IMAGES,
    TRAIN_LABELS,
    VAL_LABELS,
]:
    p.mkdir(parents=True, exist_ok=True)


def augment_all_dataset():

    image_files = [
        p for p in OUTPUT_DATASET.glob("*.png")
        if "_dark" not in p.stem
        and "_bright" not in p.stem
        and "_lightgray" not in p.stem
        and "_darkgray" not in p.stem
    ]

    print("Original images found:", len(image_files))

    augmented_names = []

    for image_path in image_files:

        stem = image_path.stem

        label_path = OUTPUT_DATASET / f"{stem}.txt"

        if not label_path.exists():
            continue

        with Image.open(image_path) as im:
            img = im.convert("RGB")

        # Dark Gray
        """
        gray_dark = img.convert("L").convert("RGB")
        gray_dark = ImageEnhance.Brightness(
            gray_dark
        ).enhance(0.6)

        name = f"{stem}_darkgray"

        gray_dark.save(
            OUTPUT_DATASET / f"{name}.png"
        )

        shutil.copy(
            label_path,
            OUTPUT_DATASET / f"{name}.txt"
        )

        augmented_names.append(name)
        """
        """
        # Light Gray
        gray_light = img.convert("L").convert("RGB")
        gray_light = ImageEnhance.Brightness(
            gray_light
        ).enhance(1.4)

        name = f"{stem}_lightgray"

        gray_light.save(
            OUTPUT_DATASET / f"{name}.png"
        )

        shutil.copy(
            label_path,
            OUTPUT_DATASET / f"{name}.txt"
        )

        augmented_names.append(name)
        """
       
        # Bright
        bright = ImageEnhance.Brightness(
            img
        ).enhance(1.15)

        name = f"{stem}_bright"

        bright.save(
            OUTPUT_DATASET / f"{name}.png"
        )

        shutil.copy(
            label_path,
            OUTPUT_DATASET / f"{name}.txt"
        )

        augmented_names.append(name)
    
        # Dark
        dark = ImageEnhance.Brightness(
            img
        ).enhance(0.85)

        name = f"{stem}_dark"

        dark.save(
            OUTPUT_DATASET / f"{name}.png"
        )

        shutil.copy(
            label_path,
            OUTPUT_DATASET / f"{name}.txt"
        )

        augmented_names.append(name)
        
    return augmented_names

# ============================================================
# ROTATION AUGMENTATION
# ============================================================
def rotate_normalized_point(x, y, angle):

    if angle == 90:
        return y, 1.0 - x

    elif angle == 180:
        return 1.0 - x, 1.0 - y

    elif angle == 270:
        return 1.0 - y, x

    return x, y
def rotate_point(
    x,
    y,
    cx,
    cy,
    angle_deg
):
    angle = math.radians(angle_deg)

    tx = x - cx
    ty = y - cy

    rx = (
        tx * math.cos(angle)
        - ty * math.sin(angle)
    )

    ry = (
        tx * math.sin(angle)
        + ty * math.cos(angle)
    )

    return (
        rx + cx,
        ry + cy
    )


def rotate_polygon_normalized(
    coords,
    width,
    height,
    angle_deg
):
    """
    coords =
    [x1,y1,x2,y2,...]
    normalized coordinates
    """

    cx = width / 2
    cy = height / 2

    pts = []

    for i in range(0, len(coords), 2):

        x = coords[i] * width
        y = coords[i + 1] * height

        xr, yr = rotate_point(
            x,
            y,
            cx,
            cy,
            angle_deg
        )

        pts.append((xr, yr))

    return pts


def create_rotated_augmentations():

    image_files = list(
        OUTPUT_DATASET.glob("*.png")
    )

    created = []

    print()
    print("Creating rotated images...")

    for image_path in image_files:

        label_path = (
            OUTPUT_DATASET /
            f"{image_path.stem}.txt"
        )

        if not label_path.exists():
            continue

        with Image.open(image_path) as img:

            img = img.convert("RGB")

            width, height = img.size

            with open(
                label_path,
                "r",
                encoding="utf-8"
            ) as f:

                label_lines = [
                    x.strip()
                    for x in f.readlines()
                    if x.strip()
                ]

            for angle in ROTATION_ANGLES:

                rotated_img = img.transpose(
                    {
                        90: Image.Transpose.ROTATE_90,
                        180: Image.Transpose.ROTATE_180,
                        270: Image.Transpose.ROTATE_270,
                    }[angle]
                )

                new_name = (
                    f"{image_path.stem}_rot{angle}"
                )

                rotated_img.save(
                    OUTPUT_DATASET /
                    f"{new_name}.png"
                )

                rotated_labels = []

                for line in label_lines:

                    parts = line.split()

                    class_id = parts[0]

                    coords = list(
                        map(
                            float,
                            parts[1:]
                        )
                    )

                    values = [class_id]

                    for i in range(0, len(coords), 2):

                        x = coords[i]
                        y = coords[i + 1]

                        xr, yr = rotate_normalized_point(
                            x,
                            y,
                            angle
                        )

                        values.append(f"{xr:.6f}")
                        values.append(f"{yr:.6f}")

                    rotated_labels.append(
                        " ".join(values)
                    )
                with open(
                    OUTPUT_DATASET /
                    f"{new_name}.txt",
                    "w",
                    encoding="utf-8"
                ) as f:
                    f.write(
                        "\n".join(
                            rotated_labels
                        )
                    )

                created.append(new_name)

    return created
# ============================================================
# REVERSE EXPANSION
# ============================================================

def get_original_crop_box(expanded_width, expanded_height):

    if expanded_width <= expanded_height:

        original_width = (expanded_width + 1) // 2
        radius = original_width // 2
        original_height = expanded_height - 2 * radius

    else:

        original_height = (expanded_height + 1) // 2
        radius = original_height // 2
        original_width = expanded_width - 2 * radius

    left = radius
    top = radius
    right = left + original_width
    bottom = top + original_height

    return left, top, right, bottom


# ============================================================
# LOAD JSON
# ============================================================

with open(LABEL_STUDIO_JSON, "r", encoding="utf-8") as f:
    tasks = json.load(f)

print("Tasks:", len(tasks))

# ============================================================
# IMAGE LOOKUP
# ============================================================

image_lookup = {}

for f in EXPANDED_IMAGES_DIR.glob("*.*"):
    image_lookup[f.name] = f

# ============================================================
# GEOMETRY
# ============================================================

def rectangle_to_points(result, crop_info):

    value = result["value"]

    old_w = crop_info["old_width"]
    old_h = crop_info["old_height"]

    crop_left = crop_info["crop_left"]
    crop_top = crop_info["crop_top"]

    ann_w = result.get("original_width", old_w)
    ann_h = result.get("original_height", old_h)

    scale_x = old_w / ann_w
    scale_y = old_h / ann_h

    x = float(value["x"]) / 100 * ann_w * scale_x
    y = float(value["y"]) / 100 * ann_h * scale_y

    bw = float(value["width"]) / 100 * ann_w * scale_x
    bh = float(value["height"]) / 100 * ann_h * scale_y

    rotation = float(value.get("rotation", 0))

    angle = math.radians(rotation)

    cos_a = math.cos(angle)
    sin_a = math.sin(angle)

    p1 = [x, y]

    p2 = [
        x + cos_a * bw,
        y + sin_a * bw
    ]

    p3 = [
        x + cos_a * bw - sin_a * bh,
        y + sin_a * bw + cos_a * bh
    ]

    p4 = [
        x - sin_a * bh,
        y + cos_a * bh
    ]

    pts = [p1, p2, p3, p4]

    shifted = []

    for px, py in pts:
        shifted.append([
            px - crop_left,
            py - crop_top
        ])

    return shifted


# ============================================================
# ELLIPSE
# ============================================================

def ellipse_data(result, crop_info):

    value = result["value"]

    old_w = crop_info["old_width"]
    old_h = crop_info["old_height"]

    crop_left = crop_info["crop_left"]
    crop_top = crop_info["crop_top"]

    ann_w = result.get("original_width", old_w)
    ann_h = result.get("original_height", old_h)

    scale_x = old_w / ann_w
    scale_y = old_h / ann_h

    x = float(value["x"]) / 100 * ann_w * scale_x
    y = float(value["y"]) / 100 * ann_h * scale_y

    rx = float(value["radiusX"]) / 100 * ann_w * scale_x
    ry = float(value["radiusY"]) / 100 * ann_h * scale_y

    rotation = float(value.get("rotation", 0))

    if ELLIPSE_XY_MODE == "center":
        cx = x
        cy = y
    else:
        cx = x + rx
        cy = y + ry

    cx -= crop_left
    cy -= crop_top

    return {
        "center": (cx, cy),
        "axes": (rx, ry),
        "rotation": rotation
    }


def ellipse_polygon(
    center,
    axes,
    rotation_deg,
    n_points=40
):

    cx, cy = center
    rx, ry = axes

    angle = np.deg2rad(rotation_deg)

    pts = []

    for t in np.linspace(
        0,
        2 * np.pi,
        n_points,
        endpoint=False
    ):

        x = rx * np.cos(t)
        y = ry * np.sin(t)

        xr = (
            x * np.cos(angle)
            - y * np.sin(angle)
        )

        yr = (
            x * np.sin(angle)
            + y * np.cos(angle)
        )

        pts.append([
            cx + xr,
            cy + yr
        ])

    return pts


# ============================================================
# YOLO SEGMENTATION LINE
# ============================================================

def polygon_to_yolo(
    points,
    class_id,
    width,
    height
):

    values = [str(class_id)]

    for x, y in points:

        xn = max(0.0, min(1.0, x / width))
        yn = max(0.0, min(1.0, y / height))

        values.append(f"{xn:.6f}")
        values.append(f"{yn:.6f}")

    return " ".join(values)
MIN_AREA_PIXELS = 2.0
EPSILON = 1e-9


def polygon_area(points):
    if len(points) < 3:
        return 0.0

    area = 0.0

    for i in range(len(points)):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]

        area += x1 * y2 - x2 * y1

    return abs(area) / 2.0


def remove_consecutive_duplicate_points(
    points,
    tolerance=1e-6
):
    if not points:
        return []

    cleaned = [points[0]]

    for point in points[1:]:
        previous = cleaned[-1]

        if (
            abs(point[0] - previous[0]) >= tolerance
            or abs(point[1] - previous[1]) >= tolerance
        ):
            cleaned.append(point)

    # Check whether first and last are duplicates.
    if len(cleaned) > 1:
        first = cleaned[0]
        last = cleaned[-1]

        if (
            abs(first[0] - last[0]) < tolerance
            and abs(first[1] - last[1]) < tolerance
        ):
            cleaned.pop()

    return cleaned


def clip_polygon_against_edge(
    points,
    inside_function,
    intersection_function
):
    """
    Clip one polygon against one image boundary.
    """
    if not points:
        return []

    output = []

    previous = points[-1]
    previous_inside = inside_function(previous)

    for current in points:
        current_inside = inside_function(current)

        if current_inside:

            if not previous_inside:
                intersection = intersection_function(
                    previous,
                    current
                )

                if intersection is not None:
                    output.append(intersection)

            output.append(list(current))

        elif previous_inside:
            intersection = intersection_function(
                previous,
                current
            )

            if intersection is not None:
                output.append(intersection)

        previous = current
        previous_inside = current_inside

    return output


def intersection_with_vertical(p1, p2, border_x):
    x1, y1 = p1
    x2, y2 = p2

    dx = x2 - x1

    if abs(dx) < EPSILON:
        return [border_x, y1]

    t = (border_x - x1) / dx
    y = y1 + t * (y2 - y1)

    return [border_x, y]


def intersection_with_horizontal(p1, p2, border_y):
    x1, y1 = p1
    x2, y2 = p2

    dy = y2 - y1

    if abs(dy) < EPSILON:
        return [x1, border_y]

    t = (border_y - y1) / dy
    x = x1 + t * (x2 - x1)

    return [x, border_y]


def clip_polygon_to_image(
    original_points,
    width,
    height
):
    """
    Clip a rectangle, ellipse or other polygon to the image.

    Outside sections are removed.
    Intersections with image borders are added.
    The resulting polygon can contain more than four points.
    """
    points = [
        [float(x), float(y)]
        for x, y in original_points
    ]

    if len(points) < 3:
        return []

    # Left boundary: x >= 0
    points = clip_polygon_against_edge(
        points,
        inside_function=lambda p: p[0] >= 0.0,
        intersection_function=lambda p1, p2:
            intersection_with_vertical(p1, p2, 0.0)
    )

    # Right boundary: x <= width
    points = clip_polygon_against_edge(
        points,
        inside_function=lambda p: p[0] <= width,
        intersection_function=lambda p1, p2:
            intersection_with_vertical(p1, p2, width)
    )

    # Top boundary: y >= 0
    points = clip_polygon_against_edge(
        points,
        inside_function=lambda p: p[1] >= 0.0,
        intersection_function=lambda p1, p2:
            intersection_with_horizontal(p1, p2, 0.0)
    )

    # Bottom boundary: y <= height
    points = clip_polygon_against_edge(
        points,
        inside_function=lambda p: p[1] <= height,
        intersection_function=lambda p1, p2:
            intersection_with_horizontal(p1, p2, height)
    )

    points = remove_consecutive_duplicate_points(points)

    if len(points) < 3:
        return []

    if polygon_area(points) < MIN_AREA_PIXELS:
        return []

    return points
# ============================================================
# CREATE DATASET
# ============================================================

generated_images = []

for task in tasks:

    image_name = Path(
        task["data"]["image"]
    ).name

    if image_name not in image_lookup:
        print("Missing:", image_name)
        continue

    image_path = image_lookup[image_name]

    with Image.open(image_path) as im:
        pil_img = im.convert("RGB")

    expanded_w, expanded_h = pil_img.size

    left, top, right, bottom = get_original_crop_box(
        expanded_w,
        expanded_h
    )

    cropped = pil_img.crop(
        (left, top, right, bottom)
    )

    new_w, new_h = cropped.size

    crop_info = {
        "old_width": expanded_w,
        "old_height": expanded_h,
        "crop_left": left,
        "crop_top": top,
        "new_width": new_w,
        "new_height": new_h,
    }

    label_lines = []

    for ann in task.get("annotations", []):

        for result in ann.get("result", []):

            rtype = result["type"]

            # -----------------------------------
            # RECTANGLE
            # -----------------------------------

            if rtype == "rectanglelabels":

                label = result["value"]["rectanglelabels"][0]

                if label not in CLASS_MAP:
                    continue

                class_id = CLASS_MAP[label]

                pts = rectangle_to_points(
                    result,
                    crop_info
                )

                clipped_pts = clip_polygon_to_image(
                    original_points=pts,
                    width=new_w - 1,
                    height=new_h - 1
                )

                if len(clipped_pts) < 3:
                    print(
                        f"Skipping rectangle outside crop: "
                        f"{image_name}"
                    )
                    continue

                label_lines.append(
                    polygon_to_yolo(
                        clipped_pts,
                        class_id,
                        new_w,
                        new_h
                    )
                )
            # -----------------------------------
            # ELLIPSE
            # -----------------------------------

            elif rtype == "ellipselabels":

                label = result["value"]["ellipselabels"][0]

                if label not in CLASS_MAP:
                    continue

                class_id = CLASS_MAP[label]

                ellipse = ellipse_data(
                    result,
                    crop_info
                )
                poly = ellipse_polygon(
                    ellipse["center"],
                    ellipse["axes"],
                    ellipse["rotation"],
                    ELLIPSE_POINTS
                )

                clipped_poly = clip_polygon_to_image(
                    original_points=poly,
                    width=new_w - 1,
                    height=new_h - 1
                )

                if len(clipped_poly) < 3:
                    print(
                        f"Skipping ellipse outside crop: "
                        f"{image_name}"
                    )
                    continue

                label_lines.append(
                    polygon_to_yolo(
                        clipped_poly,
                        class_id,
                        new_w,
                        new_h
                    )
                )

    if len(label_lines) == 0:
        continue

    output_image = OUTPUT_DATASET / f"{Path(image_name).stem}.png"

    cropped.save(output_image)

    output_label = OUTPUT_DATASET / f"{Path(image_name).stem}.txt"

    with open(output_label, "w") as f:
        f.write("\n".join(label_lines))

    generated_images.append(
        Path(image_name).stem
    )

    print(
        f"Processed: {image_name} "
        f"({len(label_lines)} labels)"
    )
  
# ============================================================
# AUGMENT ENTIRE DATASET
# ============================================================

print()
print("Creating augmentations...")

augmented_names = augment_all_dataset()

generated_images.extend(
    augmented_names
)
rotated_names = create_rotated_augmentations()

generated_images.extend(
    rotated_names
)

print(
    "Total samples after augmentation:",
    len(generated_images)
)


import gc
gc.collect()



print()
print("================================================")
print("DONE")
print("Dataset:", OUTPUT_DATASET)
print("================================================")