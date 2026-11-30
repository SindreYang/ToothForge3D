"""在本机 WSL2 Runner 上验证 36 号牙的 MeshLib BVH-SDF 重建。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from sindre.utils3d import SindreMesh, remesh_by_meshlib_bvh


def _sha256(path: Path) -> str:
    """计算本地输入文件的 SHA256。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sample_surface(mesh: SindreMesh, limit: int = 4096) -> np.ndarray:
    """确定性采样网格顶点和三角面中心。"""
    vertex_ids = np.linspace(
        0, len(mesh.vertices) - 1,
        min(len(mesh.vertices), limit // 2),
        dtype=np.int64,
    )
    face_ids = np.linspace(
        0, len(mesh.faces) - 1,
        min(len(mesh.faces), limit // 2),
        dtype=np.int64,
    )
    return np.vstack((
        mesh.vertices[vertex_ids],
        mesh.vertices[mesh.faces[face_ids]].mean(axis=1),
    ))


def _topology(mesh: SindreMesh) -> dict:
    """统计网格边流形、绕向、边界连通分量及自交。"""
    faces = np.asarray(mesh.faces, dtype=np.int64)
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    edges = np.concatenate((
        faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]
    ), axis=0)
    unique_edges, inverse, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    balance = np.bincount(
        inverse, weights=np.where(edges[:, 0] < edges[:, 1], 1.0, -1.0)
    )
    boundary_edges = unique_edges[counts == 1]
    boundary_components = 0
    boundary_branches = 0
    if len(boundary_edges):
        boundary_vertices = np.unique(boundary_edges)
        remap = np.full(len(vertices), -1, dtype=np.int64)
        remap[boundary_vertices] = np.arange(len(boundary_vertices))
        boundary_graph_edges = remap[boundary_edges]
        degrees = np.bincount(
            boundary_graph_edges.ravel(), minlength=len(boundary_vertices)
        )
        boundary_branches = int(np.count_nonzero(degrees != 2))
        graph = coo_matrix(
            (
                np.ones(len(boundary_graph_edges)),
                (boundary_graph_edges[:, 0], boundary_graph_edges[:, 1]),
            ),
            shape=(len(boundary_vertices), len(boundary_vertices)),
        )
        boundary_components = int(connected_components(
            graph, directed=False, return_labels=False
        ))
    face_starts = np.cumsum(counts) - counts
    edge_order = np.argsort(inverse, kind="stable")
    paired = edge_order[face_starts[counts == 2]]
    face_pairs = np.column_stack((
        paired // 3, edge_order[face_starts[counts == 2] + 1] // 3
    ))
    face_graph = coo_matrix(
        (np.ones(len(face_pairs)), (face_pairs[:, 0], face_pairs[:, 1])),
        shape=(len(faces), len(faces)),
    )
    components = int(connected_components(
        face_graph, directed=False, return_labels=False
    ))
    collisions = None
    try:
        from meshlib import mrmeshpy
        native = mesh.to_meshlib
        collisions = int(len(mrmeshpy.findSelfCollidingTriangles(
            mrmeshpy.MeshPart(native)
        )))
    except Exception as exc:
        collisions = {"error": str(exc)}
    return {
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
        "nonmanifold_edges": int(np.count_nonzero(counts > 2)),
        "winding_conflicts": int(np.count_nonzero((counts == 2) & (balance != 0))),
        "boundary_edges": int(len(boundary_edges)),
        "boundary_components": boundary_components,
        "boundary_branches": boundary_branches,
        "connected_components": components,
        "self_intersection_pairs": collisions,
        "edge_length_median": float(np.median(
            np.linalg.norm(vertices[unique_edges[:, 0]] - vertices[unique_edges[:, 1]], axis=1)
        )),
    }


def _densify_closed_line(points: np.ndarray, max_step: float) -> np.ndarray:
    """按最大线段长度重采样闭合折线。"""
    points = np.asarray(points, dtype=np.float64)
    if np.linalg.norm(points[0] - points[-1]) > 1e-10:
        points = np.vstack((points, points[0]))
    segments = np.diff(points, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    counts = np.maximum(1, np.ceil(lengths / max_step).astype(np.int64))
    samples = [
        points[i] + np.arange(int(count), dtype=np.float64)[:, None] / count * segments[i]
        for i, count in enumerate(counts)
    ]
    dense = np.vstack(samples)
    return np.vstack((dense, dense[0]))


def _geometry(mesh: SindreMesh, reference: SindreMesh, margin: np.ndarray) -> dict:
    """计算相对参考冠的双向表面距离及颈缘误差。"""
    margin = _densify_closed_line(margin, 0.025)
    reference_samples = _sample_surface(reference)
    output_samples = _sample_surface(mesh)
    ref_to_output = mesh.get_distance(reference_samples)
    output_to_ref = reference.get_distance(output_samples)
    margin_distance = mesh.get_closest_point(
        margin, return_distance=True
    )[1]
    topology = _topology(mesh)
    margin_error = None
    if topology["boundary_edges"]:
        edges = np.concatenate((
            mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]
        ), axis=0)
        unique, counts = np.unique(
            np.sort(edges, axis=1), axis=0, return_counts=True
        )
        boundary_vertices = np.unique(unique[counts == 1])
        boundary_points = mesh.vertices[boundary_vertices]
        margin_to_boundary = cKDTree(boundary_points).query(margin, k=1)[0]
        boundary_to_margin = cKDTree(margin).query(boundary_points, k=1)[0]
        margin_error = {
            "p95": float(max(
                np.percentile(margin_to_boundary, 95),
                np.percentile(boundary_to_margin, 95),
            )),
            "max": float(max(
                np.max(margin_to_boundary), np.max(boundary_to_margin)
            )),
        }
    return {
        "topology": topology,
        "surface_p95": float(max(
            np.percentile(ref_to_output, 95),
            np.percentile(output_to_ref, 95),
        )),
        "surface_max": float(max(
            np.max(ref_to_output), np.max(output_to_ref)
        )),
        "reference_to_output_p95": float(np.percentile(ref_to_output, 95)),
        "output_to_reference_p95": float(np.percentile(output_to_ref, 95)),
        "margin_to_surface_p95": float(np.percentile(margin_distance, 95)),
        "margin_to_surface_max": float(np.max(margin_distance)),
        "margin_to_boundary": margin_error,
    }


def _render(mesh: SindreMesh, margin: np.ndarray, output: Path, label: str) -> list[str]:
    """保存颊侧、近远中侧和咬合侧三视图；渲染失败不影响几何报告。"""
    from vedo import Line, Mesh, Plotter

    center = (mesh.vertices.min(axis=0) + mesh.vertices.max(axis=0)) * 0.5
    radius = float(np.linalg.norm(mesh.vertices - center, axis=1).max())
    cameras = {
        "buccal": (center + np.array([0.0, -4.0 * radius, 0.0]), [0.0, 0.0, 1.0]),
        "proximal": (center + np.array([4.0 * radius, 0.0, 0.0]), [0.0, 0.0, 1.0]),
        "occlusal": (center + np.array([0.0, 0.0, 4.0 * radius]), [0.0, 1.0, 0.0]),
    }
    saved = []
    for view, (position, up) in cameras.items():
        path = output / f"{label}_{view}.png"
        plotter = Plotter(offscreen=True, size=(1200, 900), axes=1, bg="white")
        surface = Mesh([mesh.vertices, mesh.faces]).c("#d8d8d8").lighting("plastic")
        line = Line(margin).c("#d62728").lw(3)
        plotter.show(
            surface,
            line,
            camera={
                "pos": position.tolist(),
                "focalPoint": center.tolist(),
                "viewup": up,
            },
            resetcam=True,
        )
        plotter.screenshot(str(path))
        plotter.close()
        saved.append(str(path))
    return saved


def main() -> None:
    """执行原始解码、现有修复和两档 MeshLib SDF 的本地对照。"""
    project = Path(os.environ["TF_PROJECT"])
    regression_root = project / "outputs/regression"
    base = regression_root / "runs/46363372154-1/template_validation"
    raw_dir = regression_root / "runs/46364603977-1/fdg_diagnosis"
    output = Path(os.environ["TF_RESULTS"]) / "meshlib_sdf"
    output.mkdir(parents=True, exist_ok=False)

    raw_path = raw_dir / "fdi_36_128_raw.ply"
    reference_path = base / "fdi_36_reference.ply"
    margin_path = base / "fdi_36_fdg.npz"
    if not reference_path.is_file() or not margin_path.is_file():
        candidates = sorted(
            regression_root.glob("runs/*/template_validation/fdi_36_reference.ply"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        for candidate in candidates:
            companion = candidate.parent / "fdi_36_fdg.npz"
            if companion.is_file():
                reference_path = candidate
                margin_path = companion
                break
    if not raw_path.is_file():
        candidates = sorted(
            regression_root.glob("runs/*/fdg_diagnosis/fdi_36_128_raw.ply"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            raw_path = candidates[0]
    for path in (raw_path, reference_path, margin_path):
        if not path.is_file():
            raise FileNotFoundError(f"本机历史回归数据不存在：{path}")

    source = SindreMesh(str(raw_path))
    reference = SindreMesh(str(reference_path))
    with np.load(margin_path, allow_pickle=False) as data:
        margin = np.asarray(data["margin_line_mm"], dtype=np.float64)
    if len(margin) < 4 or not np.isfinite(margin).all():
        raise ValueError("36 号牙参考颈缘数据无效")

    report = {
        "fdi": 36,
        "source": str(raw_path),
        "source_sha256": _sha256(raw_path),
        "reference": str(reference_path),
        "reference_sha256": _sha256(reference_path),
        "margin": str(margin_path),
        "sindre_sha": os.environ.get("SINDRE_SHA"),
        "results": [],
        "complete": False,
    }

    def record(label: str, mesh: SindreMesh, method_report: dict | None = None) -> None:
        started = perf_counter()
        metrics = _geometry(mesh, reference, margin)
        mesh_path = output / f"fdi_36_{label}.ply"
        mesh.save(str(mesh_path))
        try:
            renders = _render(mesh, margin, output, f"fdi_36_{label}")
            render_error = None
        except Exception as exc:
            renders = []
            render_error = str(exc)
        row = {
            "label": label,
            "mesh": str(mesh_path),
            "metrics": metrics,
            "method": method_report,
            "renders": renders,
            "render_error": render_error,
            "analysis_seconds": round(perf_counter() - started, 3),
        }
        report["results"].append(row)
        (output / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        print(json.dumps({
            "event": "meshlib_sdf_result",
            "label": label,
            "mesh": str(mesh_path),
            "surface_p95": metrics["surface_p95"],
            "surface_max": metrics["surface_max"],
            "margin_to_surface_max": metrics["margin_to_surface_max"],
            "topology": metrics["topology"],
            "method": method_report,
            "renders": renders,
            "render_error": render_error,
        }, ensure_ascii=False, allow_nan=False), flush=True)

    record("raw", source)

    try:
        from src.fix_mesh import CrownMeshRepair
        started = perf_counter()
        fixed_v, fixed_f, detail = CrownMeshRepair().fix(
            source.vertices, source.faces, margin
        )
        existing = SindreMesh([fixed_v, fixed_f])
        detail = {
            key: value.item() if isinstance(value, np.generic) else value
            for key, value in detail.items()
            if isinstance(value, (str, bool, int, float, np.integer, np.floating))
        }
        detail["elapsed_seconds"] = round(perf_counter() - started, 3)
        record("existing_repair", existing, detail)
    except Exception as exc:
        report["results"].append({
            "label": "existing_repair",
            "error": str(exc),
        })
        print(json.dumps({
            "event": "meshlib_sdf_baseline_error",
            "label": "existing_repair",
            "error": str(exc),
        }, ensure_ascii=False), flush=True)

    for voxel in (0.08, 0.05):
        label = f"meshlib_{voxel:.2f}mm"
        started = perf_counter()
        try:
            vertices, faces, diagnostics = remesh_by_meshlib_bvh(
                source.vertices,
                source.faces,
                voxel_size=voxel,
                max_voxels=8_000_000,
                padding_voxels=4,
                margin_line=margin,
                margin_tolerance=0.25,
                orientation_reference=reference,
                use_cuda=False,
                return_diagnostics=True,
            )
            diagnostics["elapsed_seconds_total"] = round(perf_counter() - started, 3)
            result = SindreMesh([vertices, faces])
            record(label, result, diagnostics)
        except Exception as exc:
            report["results"].append({
                "label": label,
                "error": str(exc),
                "elapsed_seconds": round(perf_counter() - started, 3),
            })
            (output / "report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            print(json.dumps({
                "event": "meshlib_sdf_method_error",
                "label": label,
                "error": str(exc),
            }, ensure_ascii=False), flush=True)

    report["complete"] = True
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(json.dumps({
        "event": "meshlib_sdf_summary",
        "fdi": 36,
        "results": len(report["results"]),
        "output": str(output),
        "complete": True,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
