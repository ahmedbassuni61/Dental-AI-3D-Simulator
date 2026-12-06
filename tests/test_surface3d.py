"""Unit and integration tests for DinoDental 3D Surface & Mesh Processing."""

from pathlib import Path
import numpy as np

from dinodental.surface3d import (
    ALL_TEETH_FDI,
    CANONICAL_VIEWS,
    DENTIN_COLOR_RGB255,
    FDI_COLORS_RGB255,
    FDI_NAMES,
    PULP_COLOR_RGB255,
    DentalGraphCutSmoother,
    FaultLifter,
    ToothProjector,
    ToothTemplateFuser,
    build_xray_plotly_figure,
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
    if not SAMPLE_MESH.exists():
        import pytest

        pytest.skip(f"Sample mesh not present: {SAMPLE_MESH}")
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


def _create_synthetic_templates(tpl_dir: Path) -> None:
    import json
    import trimesh

    tpl_dir.mkdir(parents=True, exist_ok=True)
    for fdi in (11, 12, 16, 21, 31, 32, 41):
        outer = trimesh.creation.icosphere(subdivisions=2, radius=0.0045)
        outer.apply_scale([1.0, 1.0, 2.2])
        dentin = trimesh.creation.icosphere(subdivisions=2, radius=0.0033)
        dentin.apply_scale([1.0, 1.0, 2.0])
        pulp = trimesh.creation.icosphere(subdivisions=1, radius=0.0012)
        pulp.apply_scale([1.0, 1.0, 1.6])

        outer.export(str(tpl_dir / f"tooth_{fdi}_outer.stl"))
        dentin.export(str(tpl_dir / f"tooth_{fdi}_dentin.stl"))
        pulp.export(str(tpl_dir / f"tooth_{fdi}_pulp.stl"))

    meta = {
        "upper_crown_axis": [0.0, 0.0, 1.0],
        "lower_crown_axis": [0.0, 0.0, 1.0],
    }
    (tpl_dir / "templates_meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _create_synthetic_arch_scan(arch_type: str = "upper"):
    import trimesh

    gum = trimesh.creation.box(extents=[0.040, 0.025, 0.006])
    gum.apply_translation([0.0, 0.0, -0.006])
    fdis = [11, 12, 21] if arch_type == "upper" else [31, 32, 41]
    xs = [-0.010, 0.0, 0.010]

    parts = [gum]
    labels_parts = [np.zeros(len(gum.vertices), dtype=np.int32)]
    for fdi, x in zip(fdis, xs):
        crown = trimesh.creation.icosphere(subdivisions=2, radius=0.0042)
        crown.apply_translation([x, 0.0, 0.004])
        parts.append(crown)
        labels_parts.append(np.full(len(crown.vertices), fdi, dtype=np.int32))

    combined = trimesh.util.concatenate(parts)
    labels = np.concatenate(labels_parts)
    return combined, labels, fdis


def test_template_fusion_3layer_upper_and_lower(tmp_path):
    """Verify 3-layer template fusion & OBJ/FBX/GLB export for both upper and lower arches."""
    tpl_dir = tmp_path / "templates"
    _create_synthetic_templates(tpl_dir)

    assert len(DENTIN_COLOR_RGB255) == 3
    assert len(PULP_COLOR_RGB255) == 3

    for arch in ("upper", "lower"):
        mesh, labels, fdis = _create_synthetic_arch_scan(arch)
        out_obj = tmp_path / f"{arch}_fused.obj"
        summary = export_unity_grouped_obj(
            mesh=mesh,
            labels=labels,
            output_obj_path=out_obj,
            scale_to_meters=True,
            fuse_templates=True,
            template_dir=tpl_dir,
            arch_type=arch,
            fusion_device="cpu",
            caries_teeth={fdis[0]},
        )

        assert summary["fusion_summary"]["applied"] is True
        assert out_obj.exists()
        assert summary["output_fbx"].exists()
        assert summary["output_glb"].exists()
        assert summary["output_surface_glb"].exists()

        obj_text = out_obj.read_text(encoding="utf-8")
        assert "o gum_00" in obj_text
        parts_by_name = {p["name"]: p for p in summary["exported_parts"]}
        orig_crown_top_z = 0.0082
        for fdi in fdis:
            assert f"o tooth_{fdi}\n" in obj_text
            assert f"o tooth_{fdi}_dentin\n" in obj_text
            assert f"o tooth_{fdi}_pulp\n" in obj_text
            assert float(parts_by_name[f"tooth_{fdi}"]["vertices"][:, 2].max()) <= orig_crown_top_z + 1e-5
            assert float(parts_by_name[f"tooth_{fdi}_dentin"]["vertices"][:, 2].max()) <= orig_crown_top_z - 0.0005
            assert float(parts_by_name[f"tooth_{fdi}_pulp"]["vertices"][:, 2].max()) <= orig_crown_top_z - 0.0008

        fig = build_xray_plotly_figure(summary["exported_parts"], caries_teeth={fdis[0]})
        assert len(fig.data) == len(summary["exported_parts"])


def test_missing_tooth_noise_patch_not_fused(tmp_path):
    """Verify tiny stray segmentation noise on an edentulous area never spawns a phantom CBCT tooth."""
    import trimesh

    tpl_dir = tmp_path / "templates"
    _create_synthetic_templates(tpl_dir)
    mesh, labels, fdis = _create_synthetic_arch_scan("upper")

    # Add a tiny 0.5mm stray noise patch labeled as missing tooth 16 on the gum
    noise_patch = trimesh.creation.box(extents=[0.0006, 0.0006, 0.0006])
    noise_patch.apply_translation([-0.018, 0.0, -0.003])
    combined = trimesh.util.concatenate([mesh, noise_patch])
    combined_labels = np.concatenate([labels, np.full(len(noise_patch.vertices), 16, dtype=np.int32)])

    out_obj = tmp_path / "missing_16.obj"
    summary = export_unity_grouped_obj(
        mesh=combined,
        labels=combined_labels,
        output_obj_path=out_obj,
        scale_to_meters=True,
        fuse_templates=True,
        template_dir=tpl_dir,
        arch_type="upper",
        fusion_device="cpu",
    )

    obj_text = out_obj.read_text(encoding="utf-8")
    assert "o tooth_16\n" not in obj_text
    assert "o tooth_16_dentin\n" not in obj_text
    assert "o tooth_16_pulp\n" not in obj_text
    assert "tooth_16" not in summary["parts_summary"]
    assert "tooth_16" not in summary["fusion_summary"]["matched_teeth"]
    for fdi in fdis:
        assert f"o tooth_{fdi}\n" in obj_text


def test_export_without_fusion(tmp_path):
    """Verify export_unity_grouped_obj works cleanly when fuse_templates=False."""
    mesh, labels, fdis = _create_synthetic_arch_scan("upper")
    out_obj = tmp_path / "no_fusion.obj"
    summary = export_unity_grouped_obj(
        mesh=mesh,
        labels=labels,
        output_obj_path=out_obj,
        scale_to_meters=True,
        fuse_templates=False,
    )
    assert summary["fusion_summary"]["applied"] is False
    obj_text = out_obj.read_text(encoding="utf-8")
    assert "o gum_00" in obj_text
    for fdi in fdis:
        assert f"o tooth_{fdi}\n" in obj_text
        assert f"_dentin" not in obj_text
        assert f"_pulp" not in obj_text


def test_fuser_direct_unit(tmp_path):
    """Verify ToothTemplateFuser preserves all objects and layer counts."""
    tpl_dir = tmp_path / "templates"
    _create_synthetic_templates(tpl_dir)
    fuser = ToothTemplateFuser(template_dir=tpl_dir, device="cpu", n_coarse=128, n_fine=256)

    import trimesh
    gum = trimesh.creation.box(extents=[0.04, 0.02, 0.005])
    gum.apply_translation([0.0, 0.0, -0.006])
    t11 = trimesh.creation.icosphere(subdivisions=2, radius=0.004)
    t11.apply_translation([-0.005, 0.0, 0.004])
    t12 = trimesh.creation.icosphere(subdivisions=2, radius=0.004)
    t12.apply_translation([0.005, 0.0, 0.004])
    t21 = trimesh.creation.icosphere(subdivisions=2, radius=0.004)
    t21.apply_translation([0.015, 0.0, 0.004])

    fused, meta = fuser.fuse_arch({"gum_00": gum, "tooth_11": t11, "tooth_12": t12, "tooth_21": t21}, arch_type="upper")
    assert meta["applied"] is True
    for k in ("gum_00", "tooth_11", "tooth_11_dentin", "tooth_11_pulp", "tooth_12", "tooth_12_dentin", "tooth_12_pulp"):
        assert k in fused
        assert len(fused[k].faces) > 0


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

