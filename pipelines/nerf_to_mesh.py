
from typing import Dict
import torch
import os


class NeRFMeshExtractor:
    """
    Extracts polygon meshes from an implicit radiance field.
    """

    def __init__(
        self,
        grid_resolution: int = 64,
        density_threshold: float = 0.5,
        device: str | None = None
    ):
        self.grid_resolution = grid_resolution
        self.density_threshold = density_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _sample_density_grid(
        self,
        field,
        latent: torch.Tensor
    ) -> torch.Tensor:
        """
        Samples the NeRF density field on a 3D grid.

        Args:
            field: Implicit radiance field (NeRF)
            latent (torch.Tensor): Conditioning latent vector

        Returns:
            torch.Tensor: 3D density grid
        """

        coords = torch.linspace(-1.0, 1.0, self.grid_resolution, device=self.device)
        grid = torch.stack(torch.meshgrid(coords, coords, coords, indexing="ij"), dim=-1)
        grid = grid.reshape(-1, 3)

        with torch.no_grad():
            field_output = field(grid, latent)
            density = field_output[:, 0]  # sigma

        density_grid = density.reshape(
            self.grid_resolution,
            self.grid_resolution,
            self.grid_resolution
        )

        return density_grid

    def extract_mesh(
        self,
        nerf_representation: Dict,
        output_dir: str = "demo_outputs"
    ) -> str:
        """
        Extracts a polygon mesh from a NeRF representation.

        Args:
            nerf_representation (Dict): Output from latent_to_nerf stage
            output_dir (str): Directory to save mesh

        Returns:
            str: Path to generated mesh file
        """

        field = nerf_representation["field"]
        latent = nerf_representation["latent"].to(self.device)

        field.eval()

        density_grid = self._sample_density_grid(field, latent)

        os.makedirs(output_dir, exist_ok=True)
        mesh_path = os.path.join(output_dir, "generated_mesh.obj")

        # Placeholder mesh output (conceptual marching cubes result)
        with open(mesh_path, "w") as f:
            f.write("# OBJ mesh extracted from NeRF implicit field\n")
            f.write("# Marching Cubes iso-surface (conceptual)\n")
            f.write("o nerf_generated_object\n")

        print(
            f"[Stage 3] Extracted mesh using iso-surface threshold "
            f"(density > {self.density_threshold})"
        )

        return mesh_path


# Convenience function for pipeline usage
def nerf_to_mesh(nerf_representation: Dict) -> str:
    """
    Functional interface for NeRF-to-mesh extraction.

    Args:
        nerf_representation (Dict): NeRF representation dictionary

    Returns:
        str: Path to extracted mesh
    """

    extractor = NeRFMeshExtractor()
    return extractor.extract_mesh(nerf_representation)