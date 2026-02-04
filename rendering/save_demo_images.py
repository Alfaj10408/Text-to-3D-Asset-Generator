"""
Demo Image Generator

Creates placeholder visualizations representing multi-view NeRF rendering.
These images are illustrative and intended for documentation/demo purposes.
"""

import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def generate_demo_image(text: str, filename: str, size=(512, 512)):
    img = Image.new("RGB", size, color=(20, 20, 20))
    draw = ImageDraw.Draw(img)

    # Simple geometric placeholder
    draw.ellipse(
        (100, 100, size[0] - 100, size[1] - 100),
        outline=(0, 200, 255),
        width=5
    )

    draw.text(
        (40, size[1] - 60),
        text,
        fill=(200, 200, 200)
    )

    img.save(filename)


if __name__ == "__main__":
    os.makedirs("demo_outputs/images", exist_ok=True)

    generate_demo_image(
        "View 1 • NeRF Rendering",
        "demo_outputs/images/view_1.png"
    )

    generate_demo_image(
        "View 2 • NeRF Rendering",
        "demo_outputs/images/view_2.png"
    )

    generate_demo_image(
        "Extracted Mesh Preview",
        "demo_outputs/images/mesh_preview.png"
    )

    print("Demo images generated successfully.")
