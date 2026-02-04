"""
Text-to-3D Asset Generator

End-to-end demo script that orchestrates the full text-to-3D pipeline:
Text → 3D Latent → NeRF → Mesh → Post-processing → Multi-view Rendering
"""

from pipelines.text_to_latent import text_to_3d_latent
from pipelines.latent_to_nerf import latent_to_nerf
from pipelines.nerf_to_mesh import nerf_to_mesh
from rendering.render_views import render_views
from utils.mesh_utils import process_mesh


def main():
    prompt = "A futuristic mechanical arm with metallic joints and matte black finish"

    print("\n==============================================")
    print("      Text-to-3D Asset Generator (Demo)        ")
    print("==============================================\n")

    # Stage 1: Text → 3D Latent
    latent_representation = text_to_3d_latent(prompt)

    # Stage 2: Latent → NeRF
    nerf_representation = latent_to_nerf(latent_representation)

    # Stage 3: NeRF → Mesh
    mesh_path = nerf_to_mesh(nerf_representation)

    # Stage 4: Mesh Post-processing
    process_mesh(mesh_path, reduction_ratio=0.5)

    # Stage 5: Multi-view Rendering
    render_views(
        nerf_representation,
        num_views=6,
        image_size=64
    )

    print("\n✅ Pipeline completed successfully")
    print(f"📦 Generated mesh saved at: {mesh_path}\n")


if __name__ == "__main__":
    main()
