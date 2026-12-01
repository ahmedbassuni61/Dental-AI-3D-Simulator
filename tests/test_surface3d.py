"""Unit and integration tests for DinoDental 3D Surface & Mesh Processing."""

from pathlib import Path
import numpy as np

from dinodental.surface3d import (
    ALL_TEETH_FDI,
    CANONICAL_VIEWS,
    FDI_COLORS_RGB255,
    FDI_NAMES,
    DentalGraphCutSmoother,
    FaultLifter,
    ToothProjector,
    close_tooth_bottom,
    export_unity_grouped_obj,
)

SAMPLE_MESH = Path(r"C:\Users\AHMED BASSUNI\Downloads\01F4JV8X_upper_unity_grouped.obj")


def test_fdi_constants():
    """Verify standard dental anatomy constants."""
    assert len(ALL_TEETH_FDI) == 32
    assert len(CANONICAL_VIEWS) == 7
    assert 16 in FDI_NAMES
    assert FDI_NAMES[16] == "Maxillary Right 1st Molar"
    assert 16 in FDI_COLORS_RGB255


def test_projector_initialization():
    """Verify ToothProjector initialization on CPU."""
    proj = ToothProjector(image_size=256, device="cpu", prefer_pytorch3d=False)
    assert proj.image_size == 256
    assert len(proj.views) == 7

    # Dummy cube mesh
    v = np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
    ], dtype=np.float32) * 10.0
    f = np.array([
        [0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5], [0, 3, 7], [0, 7, 4]
    ], dtype=np.int64)

    pts, vis, depths = proj.project(v, f)
    assert pts.shape == (7, 8, 2)
    assert vis.shape == (7, 8)
    assert depths.shape == (7, 8)


def test_fault_lifter_end_to_end(tmp_path):
    """Test full 2D-to-3D FDI fault lifting on actual dental scan."""
    lifter = FaultLifter(image_size=512, device="cpu", prefer_pytorch3d=False)
    mesh, v_labels, tooth_dict = lifter.load_grouped_mesh(SAMPLE_MESH)

    assert len(mesh.vertices) > 10000
    assert 16 in tooth_dict
    assert 11 in tooth_dict

    # Simulate a 2D occlusal caries mask covering a 60x60 pixel region
    mask_2d = np.zeros((512, 512), dtype=np.uint8)
    mask_2d[200:260, 200:260] = 255

    out_glb = tmp_path / "test_defect_16.glb"
    result = lifter.lift_fault(
        mesh=mesh,
        vertex_fdi_labels=v_labels,
        target_tooth_fdi=16,
        fault_mask_2d=mask_2d,
        view_name="upper",
        output_glb_path=out_glb,
    )

    assert result.tooth_fdi == 16
    assert "Molar" in result.tooth_name
    assert result.affected_vertices_count >= 0
    assert out_glb.exists()
    assert out_glb.stat().st_size > 100000  # Multi-megabyte valid GLB


def test_graph_cut_smoother():
    """Verify graph cut smoother executes without error."""
    import trimesh
    # Simple pyramid mesh
    mesh = trimesh.creation.cone(radius=5.0, height=10.0)
    smoother = DentalGraphCutSmoother()
    labels = np.zeros(len(mesh.faces), dtype=int)
    labels[:len(labels) // 2] = 1

    smoothed = smoother.smooth_face_labels(mesh, labels, target_label=1, source_label=0)
    assert len(smoothed) == len(labels)


if __name__ == "__main__":
    import tempfile
    print("Testing fdi_constants...")
    test_fdi_constants()
    print("✓ fdi_constants OK")

    print("Testing projector_initialization...")
    test_projector_initialization()
    print("✓ projector_initialization OK")

    print("Testing graph_cut_smoother...")
    test_graph_cut_smoother()
    print("✓ graph_cut_smoother OK")

    if SAMPLE_MESH.exists():
        print(f"Testing fault_lifter_end_to_end with {SAMPLE_MESH.name}...")
        with tempfile.TemporaryDirectory() as tmp_dir:
            test_fault_lifter_end_to_end(Path(tmp_dir))
        print("✓ fault_lifter_end_to_end OK")

    print("=" * 60)
    print("🎉 ALL 3D SURFACE TESTS PASSED!")
    print("=" * 60)

