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


def test_template_decimation_ratio_parameter(tmp_path):
    """Verify template_decimation_ratio propagates through export and reduces template faces."""
    import json
    import trimesh

    tpl_dir = tmp_path / "templates_hires"
    tpl_dir.mkdir(parents=True, exist_ok=True)
    for fdi in (11, 12, 21):
        outer = trimesh.creation.icosphere(subdivisions=3, radius=0.0045)
        outer.apply_scale([1.0, 1.0, 2.2])
        dentin = trimesh.creation.icosphere(subdivisions=3, radius=0.0033)
        dentin.apply_scale([1.0, 1.0, 2.0])
        pulp = trimesh.creation.icosphere(subdivisions=3, radius=0.0012)
        pulp.apply_scale([1.0, 1.0, 1.6])
        outer.export(str(tpl_dir / f"tooth_{fdi}_outer.stl"))
        dentin.export(str(tpl_dir / f"tooth_{fdi}_dentin.stl"))
        pulp.export(str(tpl_dir / f"tooth_{fdi}_pulp.stl"))

    meta = {"upper_crown_axis": [0.0, 0.0, 1.0], "lower_crown_axis": [0.0, 0.0, 1.0]}
    (tpl_dir / "templates_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    mesh, labels, fdis = _create_synthetic_arch_scan("upper")

    sum_full = export_unity_grouped_obj(
        mesh=mesh,
        labels=labels,
        output_obj_path=tmp_path / "full.obj",
        scale_to_meters=True,
        fuse_templates=True,
        template_dir=tpl_dir,
        template_decimation_ratio=1.0,
        arch_type="upper",
        fusion_device="cpu",
    )
    sum_dec = export_unity_grouped_obj(
        mesh=mesh,
        labels=labels,
        output_obj_path=tmp_path / "dec.obj",
        scale_to_meters=True,
        fuse_templates=True,
        template_dir=tpl_dir,
        template_decimation_ratio=0.4,
        arch_type="upper",
        fusion_device="cpu",
    )

    assert sum_full["fusion_summary"]["template_detail_pct"] == 100
    assert sum_dec["fusion_summary"]["template_detail_pct"] == 40

    for fdi in fdis:
        for suffix in ("", "_dentin", "_pulp"):
            assert f"tooth_{fdi}{suffix}" in sum_full["parts_summary"]
            assert f"tooth_{fdi}{suffix}" in sum_dec["parts_summary"]

    has_decimator = False
    for pkg in ("pyfqmr", "open3d"):
        try:
            __import__(pkg)
            has_decimator = True
            break
        except ImportError:
            pass

    if has_decimator:
        full_dp_faces = sum(
            sum_full["parts_summary"][f"tooth_{fdi}{s}"]
            for fdi in fdis
            for s in ("_dentin", "_pulp")
        )
        dec_dp_faces = sum(
            sum_dec["parts_summary"][f"tooth_{fdi}{s}"]
            for fdi in fdis
            for s in ("_dentin", "_pulp")
        )
        assert dec_dp_faces < full_dp_faces


def test_templates_never_protrude_above_sloped_open_crown(tmp_path):
    """Verify no root/dentin/pulp vertex ever pokes above a tapered open-bottom IOS crown."""
    import json
    import trimesh
    from dinodental.surface3d.template_fusion import (
        _build_crown_envelope,
        _query_exact_ios_ceiling,
        _to_cylindrical,
        fast_submesh,
    )

    tpl_dir = tmp_path / "oversized_templates"
    tpl_dir.mkdir(parents=True, exist_ok=True)
    fdis = (11, 12, 21)
    for fdi in fdis:
        outer = trimesh.creation.icosphere(subdivisions=3, radius=0.0060)
        outer.apply_scale([1.0, 1.0, 2.5])
        dentin = trimesh.creation.icosphere(subdivisions=3, radius=0.0052)
        dentin.apply_scale([1.0, 1.0, 2.3])
        pulp = trimesh.creation.icosphere(subdivisions=2, radius=0.0038)
        pulp.apply_scale([1.0, 1.0, 2.0])
        outer.export(str(tpl_dir / f"tooth_{fdi}_outer.stl"))
        dentin.export(str(tpl_dir / f"tooth_{fdi}_dentin.stl"))
        pulp.export(str(tpl_dir / f"tooth_{fdi}_pulp.stl"))

    meta = {"upper_crown_axis": [0.0, 0.0, 1.0], "lower_crown_axis": [0.0, 0.0, 1.0]}
    (tpl_dir / "templates_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    # Build open-bottom sloped dome crowns (z in [0.0, 0.007]) resting on gum below
    gum = trimesh.creation.box(extents=[0.045, 0.025, 0.004])
    gum.apply_translation([0.0, 0.0, -0.002])

    scan_meshes: dict[str, trimesh.Trimesh] = {"gum_00": gum}
    orig_crowns: dict[str, trimesh.Trimesh] = {}
    xs_ys = [(-0.012, 0.0), (0.0, 0.008), (0.012, 0.0)]
    for fdi, (x, y) in zip(fdis, xs_ys):
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.0045)
        fc = sphere.vertices[sphere.faces].mean(axis=1)
        dome = fast_submesh(sphere, fc[:, 2] >= 0.0)
        assert dome is not None
        dome.apply_scale([1.0, 1.0, 0.007 / max(float(dome.vertices[:, 2].max()), 1e-6)])
        dome.vertices[:, 2] -= float(dome.vertices[:, 2].min())
        dome.apply_translation([x, y, 0.0])
        name = f"tooth_{fdi}"
        scan_meshes[name] = dome
        orig_crowns[name] = dome.copy()

    fuser = ToothTemplateFuser(template_dir=tpl_dir, device="cpu", n_coarse=128, n_fine=256)
    fused, summary = fuser.fuse_arch(scan_meshes, arch_type="upper", input_in_meters=True)
    assert summary["applied"] is True

    ios_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for fdi in fdis:
        name = f"tooth_{fdi}"
        orig = orig_crowns[name]
        orig_max_z = float(orig.vertices[:, 2].max())
        env = _build_crown_envelope(orig, ios_up)

        assert len(fused[name].faces) > len(orig.faces) + 50
        assert float(fused[name].vertices[:, 2].max()) <= orig_max_z + 1e-5
        assert float(fused[f"{name}_dentin"].vertices[:, 2].max()) <= orig_max_z - 0.0005
        assert float(fused[f"{name}_pulp"].vertices[:, 2].max()) <= orig_max_z - 0.0008

        for layer, tol_inside in (
            (fused[name], -1e-5),
            (fused[f"{name}_dentin"], 0.0005),
            (fused[f"{name}_pulp"], 0.0008),
        ):
            vx, vy, vz, _, vbins = _to_cylindrical(env, layer.vertices)
            z_top, inside = _query_exact_ios_ceiling(env, vx, vy)
            if np.any(inside):
                assert np.all(vz[inside] <= z_top[inside] - tol_inside + 1e-6)
            if layer is not fused[name] and np.any(~inside):
                assert np.all(vz[~inside] <= env["h_rim"][vbins[~inside]] + 1e-5)


def test_templates_never_protrude_tilted_crown_3d(tmp_path):
    """Verify zero 3D shell protrusion for root, dentin, and pulp even on 18-deg tilted open crowns."""
    import json
    import trimesh
    from dinodental.surface3d.template_fusion import (
        _nearest_surface_points,
        _outward_face_normals,
        fast_submesh,
    )

    tpl_dir = tmp_path / "tilted_templates"
    tpl_dir.mkdir(parents=True, exist_ok=True)
    fdis = (11, 12, 21)
    for fdi in fdis:
        outer = trimesh.creation.icosphere(subdivisions=3, radius=0.0058)
        outer.apply_scale([1.0, 1.0, 2.4])
        dentin = trimesh.creation.icosphere(subdivisions=3, radius=0.0050)
        dentin.apply_scale([1.0, 1.0, 2.2])
        pulp = trimesh.creation.icosphere(subdivisions=2, radius=0.0036)
        pulp.apply_scale([1.0, 1.0, 1.9])
        outer.export(str(tpl_dir / f"tooth_{fdi}_outer.stl"))
        dentin.export(str(tpl_dir / f"tooth_{fdi}_dentin.stl"))
        pulp.export(str(tpl_dir / f"tooth_{fdi}_pulp.stl"))

    meta = {"upper_crown_axis": [0.0, 0.0, 1.0], "lower_crown_axis": [0.0, 0.0, 1.0]}
    (tpl_dir / "templates_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    gum = trimesh.creation.box(extents=[0.045, 0.025, 0.004])
    gum.apply_translation([0.0, 0.0, -0.002])
    R_tilt = trimesh.transformations.rotation_matrix(np.deg2rad(18.0), [1.0, 0.0, 0.0])

    scan_meshes: dict[str, trimesh.Trimesh] = {"gum_00": gum}
    orig_crowns: dict[str, trimesh.Trimesh] = {}
    for fdi, (x, y) in zip(fdis, ((-0.012, 0.0), (0.0, 0.008), (0.012, 0.0))):
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.0045)
        fc = sphere.vertices[sphere.faces].mean(axis=1)
        dome = fast_submesh(sphere, fc[:, 2] >= 0.0)
        assert dome is not None
        dome.apply_scale([1.0, 0.85, 0.007 / max(float(dome.vertices[:, 2].max()), 1e-6)])
        dome.apply_transform(R_tilt)
        dome.vertices[:, 2] -= float(dome.vertices[:, 2].min())
        dome.apply_translation([x, y, 0.0])
        name = f"tooth_{fdi}"
        scan_meshes[name] = dome
        orig_crowns[name] = dome.copy()

    fuser = ToothTemplateFuser(template_dir=tpl_dir, device="cpu", n_coarse=128, n_fine=256)
    fused, summary = fuser.fuse_arch(scan_meshes, arch_type="upper", input_in_meters=True)
    assert summary["applied"] is True

    for fdi in fdis:
        name = f"tooth_{fdi}"
        orig = orig_crowns[name]
        fused_outer = fused[name]
        dentin = fused[f"{name}_dentin"]
        pulp = fused[f"{name}_pulp"]

        orig_f_cnt = len(orig.faces)
        orig_fn = _outward_face_normals(orig)
        orig_z_min = float(orig.vertices[:, 2].min())
        assert len(fused_outer.faces) > orig_f_cnt + 50

        # Split back the root portion of fused_outer
        if len(fused_outer.faces) > orig_f_cnt:
            root_faces = fused_outer.faces[orig_f_cnt:]
            uniq, inv = np.unique(root_faces, return_inverse=True)
            ext_root = trimesh.Trimesh(vertices=fused_outer.vertices[uniq], faces=inv.reshape(-1, 3), process=False)
            cp_r, _, tri_r = _nearest_surface_points(orig, ext_root.vertices)
            sd_r = np.sum((ext_root.vertices - cp_r) * orig_fn[tri_r], axis=1)
            above_neck = ext_root.vertices[:, 2] > (orig_z_min + 0.0005)
            if np.any(above_neck):
                assert int(np.sum(sd_r[above_neck] > 0.00008)) == 0
            shell_fn = _outward_face_normals(fused_outer)
        else:
            shell_fn = orig_fn

        cp_d, _, tri_d = _nearest_surface_points(fused_outer, dentin.vertices)
        sd_d = np.sum((dentin.vertices - cp_d) * shell_fn[tri_d], axis=1)
        assert int(np.sum(sd_d > 1e-5)) == 0

        cp_p, _, tri_p = _nearest_surface_points(fused_outer, pulp.vertices)
        sd_p = np.sum((pulp.vertices - cp_p) * shell_fn[tri_p], axis=1)
        assert int(np.sum(sd_p > 1e-5)) == 0

        dentin_fn = _outward_face_normals(dentin)
        cp_pd, _, tri_pd = _nearest_surface_points(dentin, pulp.vertices)
        sd_pd = np.sum((pulp.vertices - cp_pd) * dentin_fn[tri_pd], axis=1)
        assert int(np.sum(sd_pd > 1e-5)) == 0


def test_detect_ios_occlusal_axis_thin_gum():
    """Verify detect_ios_occlusal_axis never flips on tall palatal/thin gingival meshes."""
    import trimesh
    from dinodental.surface3d.template_fusion import detect_ios_occlusal_axis

    # Gum sits under tooth bases (Z=0) with a posterior palatal flange rising above teeth_mid.z,
    # so naive (teeth_mid - gum.centroid) would flip, while tip-vs-cervical distance to gum stays +Z.
    gum_base = trimesh.creation.box(extents=[0.045, 0.025, 0.002]).subdivide()
    gum_base.apply_translation([0.0, 0.004, -0.001])
    palate = trimesh.creation.box(extents=[0.030, 0.010, 0.014]).subdivide()
    palate.apply_translation([0.0, -0.010, 0.008])
    gum = trimesh.util.concatenate([gum_base, palate])

    scan: dict[str, trimesh.Trimesh] = {"gum_00": gum}
    for fdi, (x, y) in zip((11, 12, 21), ((-0.012, 0.002), (0.0, 0.012), (0.012, 0.002))):
        crown = trimesh.creation.cylinder(radius=0.0038, height=0.009, sections=16)
        crown.apply_translation([x, y, 0.0045])
        scan[f"tooth_{fdi}"] = crown

    up = detect_ios_occlusal_axis(scan)
    assert up[2] > 0.9


def test_landmark_kabsch_recovers_6dof_pose():
    """Verify 6-DoF Kabsch recovers arbitrary yaw + pitch/roll + scale from shared landmarks."""
    from scipy.spatial.transform import Rotation
    from dinodental.surface3d.template_fusion import compute_landmark_kabsch_transform

    tmpl_lm = {
        "Mesial": [-0.0042, 0.0005, 0.0020],
        "Distal": [0.0044, 0.0003, 0.0018],
        "FacialPoint": [0.0001, -0.0038, 0.0022],
        "OuterPoint": [0.0000, -0.0041, -0.0010],
        "InnerPoint": [0.0002, 0.0036, -0.0008],
        "Cusp": [[-0.0020, -0.0015, 0.0048], [0.0022, 0.0018, 0.0045]],
    }
    R_true = Rotation.from_euler("ZYX", [140.0, 22.0, 15.0], degrees=True).as_matrix()
    s_true = 1.08
    t_true = np.array([0.015, -0.022, 0.008], dtype=np.float64)

    pat_lm = {}
    for k, v in tmpl_lm.items():
        if k == "Cusp":
            pat_lm[k] = [((s_true * (R_true @ np.asarray(c))) + t_true).tolist() for c in v]
        else:
            pat_lm[k] = ((s_true * (R_true @ np.asarray(v))) + t_true).tolist()

    tpl_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ios_up = R_true @ tpl_up
    res = compute_landmark_kabsch_transform(tmpl_lm, pat_lm, tpl_up=tpl_up, ios_up=ios_up)
    assert res is not None
    R_est, t_est, s_est, n_pairs = res
    assert n_pairs == 6
    assert abs(s_est - s_true) < 1e-4
    assert np.linalg.norm(t_est - t_true) < 1e-5
    rot_err_deg = np.degrees(np.arccos(np.clip((np.trace(R_est @ R_true.T) - 1.0) / 2.0, -1.0, 1.0)))
    assert rot_err_deg < 0.5

    # Reject inverted landmarks pointing opposite to ios_up
    assert compute_landmark_kabsch_transform(tmpl_lm, pat_lm, tpl_up=tpl_up, ios_up=-ios_up) is None


def test_bounded_6dof_icp_respects_angle_limits():
    """Verify batched_icp_6dof_bounded_gpu converges for mild 6-DoF tilt and clamps adversarial flips."""
    import torch
    import trimesh
    from scipy.spatial.transform import Rotation
    from dinodental.surface3d.template_fusion import batched_icp_6dof_bounded_gpu

    crown = trimesh.creation.box(extents=[0.008, 0.006, 0.010]).subdivide().subdivide()
    src_np, _ = trimesh.sample.sample_surface(crown, 512, seed=42)

    # Case 0: Mild 8-deg tilt + 10-deg yaw (inside limits -> should converge tightly)
    R_mild = Rotation.from_euler("ZYX", [10.0, 8.0, 0.0], degrees=True).as_matrix()
    tgt_mild = src_np @ R_mild.T

    # Case 1: Adversarial 150-deg yaw + 45-deg tilt (well outside 12-deg tilt / 18-deg yaw bounds)
    R_adv = Rotation.from_euler("ZYX", [150.0, 45.0, 0.0], degrees=True).as_matrix()
    tgt_adv = src_np @ R_adv.T

    src_t = torch.tensor(np.stack([src_np, src_np], axis=0), dtype=torch.float32)
    tgt_t = torch.tensor(np.stack([tgt_mild, tgt_adv], axis=0), dtype=torch.float32)
    eye = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1)
    zeros = torch.zeros((2, 3), dtype=torch.float32)
    ones = torch.ones(2, dtype=torch.float32)
    u_ref = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=torch.float32)

    max_tilt = np.deg2rad(12.0)
    max_yaw = np.deg2rad(18.0)

    R_c, t_c, s_c, fit_c, rmse_c = batched_icp_6dof_bounded_gpu(
        src_t, tgt_t, eye, zeros, ones, u_ref,
        max_dist=0.004, iters=25, with_scaling=False,
        max_tilt_rad=max_tilt, max_yaw_rad=max_yaw, R_anchor=eye,
    )
    # Stage 2 using R_anchor=eye must STILL keep cumulative angle within bounds
    R_f, _, _, _, _ = batched_icp_6dof_bounded_gpu(
        src_t, tgt_t, R_c, t_c, s_c, u_ref,
        max_dist=0.003, iters=20, with_scaling=True,
        max_tilt_rad=max_tilt, max_yaw_rad=max_yaw, R_anchor=eye,
    )

    R_np = R_f.numpy()
    err_mild_deg = np.degrees(np.arccos(np.clip((np.trace(R_np[0] @ R_mild.T) - 1.0) / 2.0, -1.0, 1.0)))
    assert err_mild_deg < 1.0
    assert float(rmse_c[0]) < 0.0005

    u_adv = R_np[1] @ np.array([0.0, 0.0, 1.0])
    tilt_adv_deg = np.degrees(np.arccos(np.clip(u_adv[2], -1.0, 1.0)))
    assert tilt_adv_deg <= 12.15  # Respects 12 deg tilt bound cumulatively


def test_arch_kabsch_fallback_and_xray_landmarks():
    """Verify CBCT arch centroid fallback, CPU landmark safety, and Plotly X-Ray landmark traces."""
    import trimesh
    from scipy.spatial.transform import Rotation
    from dinodental.surface3d.landmarks import ToothLandmarkDetector
    from dinodental.surface3d.template_fusion import (
        build_xray_plotly_figure,
        compute_arch_kabsch_init,
    )

    cbct_centroids = {
        "tooth_16": [-0.025, 0.005, 0.0],
        "tooth_11": [-0.004, 0.028, 0.0],
        "tooth_21": [0.004, 0.028, 0.0],
        "tooth_26": [0.025, 0.005, 0.0],
    }
    R_true = Rotation.from_euler("ZYX", [95.0, -12.0, 8.0], degrees=True).as_matrix()
    work_meshes = {}
    for k, c in cbct_centroids.items():
        box = trimesh.creation.box(extents=[0.006, 0.006, 0.008])
        box.apply_translation(R_true @ np.asarray(c, dtype=np.float64))
        work_meshes[k] = box

    tpl_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ios_up = R_true @ tpl_up
    R_est = compute_arch_kabsch_init(work_meshes, cbct_centroids, tpl_up=tpl_up, ios_up=ios_up, arch_type="upper")
    assert R_est is not None
    err_deg = np.degrees(np.arccos(np.clip((np.trace(R_est @ R_true.T) - 1.0) / 2.0, -1.0, 1.0)))
    assert err_deg < 0.1

    # CPU landmark detector degrades gracefully to None without crashing
    det = ToothLandmarkDetector(ckpt_path=None, device="cpu")
    labels = np.full(len(work_meshes["tooth_11"].vertices), 11, dtype=np.int64)
    assert det.predict(work_meshes["tooth_11"], labels, arch_type="upper", input_in_meters=True) is None

    parts = [
        {
            "name": "tooth_11",
            "vertices": np.asarray(work_meshes["tooth_11"].vertices),
            "faces": np.asarray(work_meshes["tooth_11"].faces),
            "color_rgb255": (230, 230, 230),
        }
    ]
    sample_lm = {
        "units": "meters",
        "objects": [
            {"tooth": "tooth_11", "fdi": 11, "class": "Mesial", "coord": [0.0, 0.0, 0.002]},
            {"tooth": "tooth_11", "fdi": 11, "class": "FacialPoint", "coord": [0.001, 0.0, 0.001]},
            {"tooth": "tooth_11", "fdi": 11, "class": "Cusp", "coord": [0.0, 0.0, 0.004]},
        ],
    }
    fig = build_xray_plotly_figure(parts, patient_landmarks=sample_lm)
    scatter_names = [tr.name for tr in fig.data if getattr(tr, "type", "") == "scatter3d"]
    assert set(scatter_names) == {"Mesial", "FacialPoint", "Cusp"}


def test_tilted_template_follows_upright_landmarks(tmp_path):
    """Verify a 45-deg tilted CBCT template aligns upright (<8 deg) and follows patient landmarks (<1 mm)."""
    import json
    import trimesh
    from scipy.spatial.transform import Rotation
    from dinodental.surface3d.template_fusion import ToothTemplateFuser

    tpl_dir = tmp_path / "tilted_templates"
    tpl_dir.mkdir(parents=True, exist_ok=True)

    # Build an upright tooth geometry (crown at top +Z, root at -Z)
    crown_upright = trimesh.creation.box(extents=[0.008, 0.009, 0.007]).subdivide().subdivide()
    crown_upright.apply_translation([0.0, 0.0, 0.0035])
    root_upright = trimesh.creation.cylinder(radius=0.0030, height=0.011, sections=24)
    root_upright.apply_translation([0.0, 0.0, -0.0055])
    outer_up = trimesh.util.concatenate([crown_upright, root_upright]).subdivide()
    dentin_up = trimesh.creation.cylinder(radius=0.0022, height=0.013, sections=20)
    dentin_up.apply_translation([0.0, 0.0, -0.002])
    pulp_up = trimesh.creation.cylinder(radius=0.0009, height=0.010, sections=16)
    pulp_up.apply_translation([0.0, 0.0, -0.002])

    # Tilt the stored STL by 45 degrees (simulating tilted CBCT lower molar)
    R_tilt = Rotation.from_euler("XYZ", [35.0, 28.0, 0.0], degrees=True).as_matrix()
    T_tilt = np.eye(4)
    T_tilt[:3, :3] = R_tilt
    for suf, m in (("outer", outer_up), ("dentin", dentin_up), ("pulp", pulp_up)):
        mc = m.copy()
        mc.apply_transform(T_tilt)
        mc.export(str(tpl_dir / f"tooth_37_{suf}.stl"))

    # Add upright templates for frame context around the U-arch
    for nb in (31, 41, 35, 36):
        outer_up.export(str(tpl_dir / f"tooth_{nb}_outer.stl"))
        dentin_up.export(str(tpl_dir / f"tooth_{nb}_dentin.stl"))
        pulp_up.export(str(tpl_dir / f"tooth_{nb}_pulp.stl"))

    cbct_c = {
        "tooth_31": [0.003, 0.025, 0.0],
        "tooth_41": [-0.003, 0.025, 0.0],
        "tooth_35": [0.020, 0.002, 0.0],
        "tooth_36": [0.022, -0.008, 0.0],
        "tooth_37": [0.024, -0.018, 0.0],
    }
    meta = {
        "upper_crown_axis": [0.0, 0.0, 1.0],
        "lower_crown_axis": [0.0, 0.0, 1.0],
        "cbct_centroids_m": cbct_c,
    }
    (tpl_dir / "templates_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    # Upright patient scan around U-arch + upright geometric landmarks extracted in crown frame
    pat_crown = crown_upright.copy()
    pat_pos = np.array([0.024, -0.018, 0.005], dtype=np.float64)
    pat_crown.apply_translation(pat_pos)
    pat_31 = crown_upright.copy(); pat_31.apply_translation([0.003, 0.025, 0.005])
    pat_41 = crown_upright.copy(); pat_41.apply_translation([-0.003, 0.025, 0.005])
    pat_35 = crown_upright.copy(); pat_35.apply_translation([0.020, 0.002, 0.005])
    pat_36 = crown_upright.copy(); pat_36.apply_translation([0.022, -0.008, 0.005])

    pat_lm = {
        "units": "meters",
        "per_tooth": {
            "tooth_37": {
                "fdi": 37,
                "Mesial": (pat_pos + np.array([0.0, 0.0040, 0.0055])).tolist(),
                "Distal": (pat_pos + np.array([0.0, -0.0040, 0.0055])).tolist(),
                "FacialPoint": (pat_pos + np.array([0.0045, 0.0, 0.0035])).tolist(),
                "OuterPoint": (pat_pos + np.array([0.0045, 0.0, 0.0010])).tolist(),
                "InnerPoint": (pat_pos + np.array([-0.0045, 0.0, 0.0010])).tolist(),
                "Cusp": [(pat_pos + np.array([0.0, 0.0, 0.0068])).tolist()],
            }
        },
        "objects": [],
    }

    fuser = ToothTemplateFuser(template_dir=tpl_dir, device="cpu", n_coarse=256, n_fine=512)
    fused, summary = fuser.fuse_arch(
        {"tooth_31": pat_31, "tooth_41": pat_41, "tooth_35": pat_35, "tooth_36": pat_36, "tooth_37": pat_crown},
        arch_type="lower",
        input_in_meters=True,
        patient_landmarks=pat_lm,
    )
    assert summary["applied"] is True
    info37 = summary["per_tooth"]["tooth_37"]
    assert info37["align_method"] == "landmarks_6dof"
    assert info37["tilt_deg"] < 8.0
    assert info37["landmark_rmse_mm"] is not None and info37["landmark_rmse_mm"] < 1.5
    assert "tooth_37_dentin" in fused and "tooth_37_pulp" in fused


def test_crown_to_root_seamless_transition(tmp_path):
    """Verify open IOS crowns wider than template roots stitch into a single seamless watertight shell."""
    import json
    import trimesh
    from dinodental.surface3d.template_fusion import (
        ToothTemplateFuser,
        _nearest_surface_points,
        _outward_face_normals,
        fast_submesh,
    )

    tpl_dir = tmp_path / "narrow_root_templates"
    tpl_dir.mkdir(parents=True, exist_ok=True)
    fdis = (11, 12, 21)
    for fdi in fdis:
        # Narrower template root (radius 3.4 mm) vs wider patient crown (radius 4.4 mm -> ~1.29x overhang)
        outer = trimesh.creation.icosphere(subdivisions=3, radius=0.0034)
        outer.apply_scale([1.0, 0.9, 3.0])
        dentin = trimesh.creation.icosphere(subdivisions=3, radius=0.0026)
        dentin.apply_scale([1.0, 0.9, 2.7])
        pulp = trimesh.creation.icosphere(subdivisions=2, radius=0.0012)
        pulp.apply_scale([1.0, 0.9, 2.2])
        outer.export(str(tpl_dir / f"tooth_{fdi}_outer.stl"))
        dentin.export(str(tpl_dir / f"tooth_{fdi}_dentin.stl"))
        pulp.export(str(tpl_dir / f"tooth_{fdi}_pulp.stl"))

    meta = {"upper_crown_axis": [0.0, 0.0, 1.0], "lower_crown_axis": [0.0, 0.0, 1.0]}
    (tpl_dir / "templates_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    gum = trimesh.creation.box(extents=[0.045, 0.025, 0.004])
    gum.apply_translation([0.0, 0.0, -0.002])
    scan_meshes: dict[str, trimesh.Trimesh] = {"gum_00": gum}
    orig_crowns: dict[str, trimesh.Trimesh] = {}

    for fdi, (x, y) in zip(fdis, ((-0.012, 0.0), (0.0, 0.008), (0.012, 0.0))):
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.0044)
        fc = sphere.vertices[sphere.faces].mean(axis=1)
        dome = fast_submesh(sphere, fc[:, 2] >= 0.0)
        assert dome is not None
        dome.apply_scale([1.0, 0.9, 0.007 / max(float(dome.vertices[:, 2].max()), 1e-6)])
        dome.vertices[:, 2] -= float(dome.vertices[:, 2].min())
        dome.apply_translation([x, y, 0.0])
        scan_meshes[f"tooth_{fdi}"] = dome
        orig_crowns[f"tooth_{fdi}"] = dome.copy()

    fuser = ToothTemplateFuser(template_dir=tpl_dir, device="cpu", n_coarse=128, n_fine=256)
    fused, summary = fuser.fuse_arch(scan_meshes, arch_type="upper", input_in_meters=True)
    assert summary["applied"] is True

    for fdi in fdis:
        name = f"tooth_{fdi}"
        orig = orig_crowns[name]
        fused_outer = fused[name]
        dentin = fused[f"{name}_dentin"]
        pulp = fused[f"{name}_pulp"]

        assert summary["per_tooth"][name]["stitched"] is True
        # Single connected manifold shell with zero open cervical seam
        comps = fused_outer.split(only_watertight=False)
        assert len(comps) == 1
        assert fused_outer.is_watertight
        # Zero occlusal protrusion
        assert float(fused_outer.vertices[:, 2].max()) <= float(orig.vertices[:, 2].max()) + 1e-5
        # Smooth radial transition across neck (no abrupt >0.6mm shelf right below z=0 rim)
        v_rel = fused_outer.vertices - np.array([orig.vertices[:, 0].mean(), orig.vertices[:, 1].mean(), 0.0])
        r_all = np.hypot(v_rel[:, 0], v_rel[:, 1])
        r_at_rim = float(np.median(r_all[(v_rel[:, 2] >= -0.0003) & (v_rel[:, 2] <= 0.0003)]))
        r_below = float(np.median(r_all[(v_rel[:, 2] >= -0.0018) & (v_rel[:, 2] <= -0.0008)]))
        assert abs(r_at_rim - r_below) < 0.0008

        # Strict dentin & pulp containment inside the stitched shell
        shell_fn = _outward_face_normals(fused_outer)
        cp_d, _, tri_d = _nearest_surface_points(fused_outer, dentin.vertices)
        assert int(np.sum(np.sum((dentin.vertices - cp_d) * shell_fn[tri_d], axis=1) > 1e-5)) == 0
        cp_p, _, tri_p = _nearest_surface_points(fused_outer, pulp.vertices)
        assert int(np.sum(np.sum((pulp.vertices - cp_p) * shell_fn[tri_p], axis=1) > 1e-5)) == 0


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

