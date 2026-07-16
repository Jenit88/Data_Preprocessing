import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# =====================================================
# PATHS
# =====================================================

image_dir = r"C:\Users\u117134\Desktop\Data_preprocessing\Split_Data\images\train"
label_dir = r"C:\Users\u117134\Desktop\Data_preprocessing\Split_Data\labels\train"

pdf_file = (
    r"C:\Users\u117134\Desktop\Data_preprocessing\Split_Data"
    r"\Train_Label_Visualization_First10.pdf"
)

# =====================================================
# SETTINGS
# =====================================================

IMAGES_PER_PAGE = 6
COLS = 2

# =====================================================
# LOAD FIRST 10 IMAGES
# =====================================================

image_files = sorted(
    [
        f for f in os.listdir(image_dir)
        if f.lower().endswith(
            (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
        )
    ]
)[:200]

print("Images selected:", len(image_files))

# =====================================================
# CREATE PDF
# =====================================================

page_items = []

with PdfPages(pdf_file) as pdf:

    for image_file in image_files:

        image_path = os.path.join(
            image_dir,
            image_file
        )

        label_file = (
            os.path.splitext(image_file)[0]
            + ".txt"
        )

        label_path = os.path.join(
            label_dir,
            label_file
        )

        image = cv2.imread(image_path)

        if image is None:
            print("Could not load:", image_file)
            continue

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        h, w = image.shape[:2]

        # ---------------------------------------------
        # DRAW LABELS
        # ---------------------------------------------

        if os.path.exists(label_path):

            with open(label_path, "r") as f:

                for line in f:

                    data = line.strip().split()

                    if len(data) < 7:
                        continue

                    class_id = int(data[0])

                    coords = np.array(
                        list(map(float, data[1:])),
                        dtype=np.float32
                    )

                    coords = coords.reshape(-1, 2)

                    coords[:, 0] *= w
                    coords[:, 1] *= h

                    pts = coords.astype(np.int32)

                    # Draw polygon
                    cv2.polylines(
                        image,
                        [pts],
                        isClosed=True,
                        color=(255, 0, 0),
                        thickness=10
                    )

                    # Draw points
                    for p in pts:
                        cv2.circle(
                            image,
                            tuple(p),
                            3,
                            (0, 255, 0),
                            -1
                        )

                    # Draw class label
                    cv2.putText(
                        image,
                        f"Class {class_id}",
                        (
                            int(pts[0][0]),
                            max(
                                20,
                                int(pts[0][1]) - 5
                            )
                        ),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2
                    )

        page_items.append(
            (
                image_file,
                image
            )
        )

        # ---------------------------------------------
        # SAVE PDF PAGE
        # ---------------------------------------------

        if len(page_items) == IMAGES_PER_PAGE:

            rows = (
                len(page_items)
                + COLS
                - 1
            ) // COLS

            fig = plt.figure(
                figsize=(11.69, 8.27)
            )

            for i, (
                filename,
                img
            ) in enumerate(page_items):

                ax = fig.add_subplot(
                    rows,
                    COLS,
                    i + 1
                )

                ax.imshow(img)
                ax.set_title(
                    filename,
                    fontsize=8
                )
                ax.axis("off")

            plt.tight_layout()

            pdf.savefig(fig)

            plt.close(fig)

            page_items = []

    # ---------------------------------------------
    # REMAINING IMAGES
    # ---------------------------------------------

    if len(page_items) > 0:

        rows = (
            len(page_items)
            + COLS
            - 1
        ) // COLS

        fig = plt.figure(
            figsize=(11.69, 8.27)
        )

        for i, (
            filename,
            img
        ) in enumerate(page_items):

            ax = fig.add_subplot(
                rows,
                COLS,
                i + 1
            )

            ax.imshow(img)

            ax.set_title(
                filename,
                fontsize=8
            )

            ax.axis("off")

        plt.tight_layout()

        pdf.savefig(fig)

        plt.close(fig)

print()
print("========================================")
print("PDF CREATED")
print(pdf_file)
print("========================================")