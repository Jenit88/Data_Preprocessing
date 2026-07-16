from PIL import Image
from pathlib import Path

input_folder = r"C:\Users\u117134\Desktop\A_boards_2_5"
output_folder = r"C:\Users\u117134\Desktop\Data_preprocessing\expand_images"

Path(output_folder).mkdir(parents=True, exist_ok=True)

for image_file in Path(input_folder).glob("*.*"):

    if image_file.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]:
        continue

    img = Image.open(image_file)

    width, height = img.size

    # Expand by half of the smaller dimension on all sides
    border = min(width, height) // 2

    new_width = width + 2 * border
    new_height = height + 2 * border

    expanded = Image.new(
        img.mode,
        (new_width, new_height),
        color=(0, 0, 0)  # black border
    )

    expanded.paste(img, (border, border))

    output_path = Path(output_folder) / image_file.name
    expanded.save(output_path)

    print(f"Saved: {output_path}")

print("Done!")