
from typing import Dict
import torch
import torch.nn as nn


class ImplicitRadianceField(nn.Module):
    """
    Minimal NeRF-style implicit neural field.

    Maps 3D spatial coordinates (x, y, z) and viewing direction
    to volume density (sigma) and color (rgb).
    """

    def __init__(self, latent_dim: int):
        super().__init__()

        self.latent_dim = latent_dim

        self.mlp = nn.Sequential(
            nn.Linear(3 + latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 4)  # (sigma, r, g, b)
        )

    def forward(self, xyz: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the implicit field.

        Args:
            xyz (torch.Tensor): Spatial coordinates, shape (N, 3)
            latent (torch.Tensor): Latent code, shape (latent_dim,)

        Returns:
            torch.Tensor: Volume density and color, shape (N, 4)
        """

        latent_expanded = latent.unsqueeze(0).expand(xyz.shape[0], -1)
        inputs = torch.cat([xyz, latent_expanded], dim=-1)
        return self.mlp(inputs)


class LatentToNeRF:
    """
    Converts a 3D latent representation into a NeRF-style implicit field.
    """

    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def build_field(self, latent_representation: Dict) -> Dict:
        """
        Constructs an implicit radiance field from a latent representation.

        Args:
            latent_representation (Dict): Output from text_to_3d_latent stage.

        Returns:
            Dict: Dictionary containing NeRF field and metadata.
        """

        latent = latent_representation["latent"].to(self.device)
        latent_dim = latent_representation["latent_dim"]

        nerf_field = ImplicitRadianceField(latent_dim).to(self.device)

        nerf_representation = {
            "prompt": latent_representation["prompt"],
            "field": nerf_field,
            "latent": latent,
            "representation_type": "implicit_radiance_field",
            "trained": False
        }

        print("[Stage 2] Constructed NeRF-style implicit radiance field")

        return nerf_representation


# Convenience function for pipeline usage
def latent_to_nerf(latent_representation: Dict) -> Dict:
    """
    Functional interface for converting latent 3D representation into NeRF.

    Args:
        latent_representation (Dict): Latent representation dictionary.

    Returns:
        Dict: NeRF representation dictionary.
    """

    converter = LatentToNeRF()
    return converter.build_field(latent_representation)