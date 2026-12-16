"""Stage 4: watertight, print-ready hand.

A Poisson surface over the scan fills the spots no camera saw. Its signed distance field is intersected with
two half-spaces (across the forearm just past the wrist, and the board) and re-meshed with marching cubes,
so the cuts come out as flat caps and the result is closed by construction.

Writes output/hand.ply / .obj / .stl (solid) and output/hand_scan.ply (the measured surface, with its holes)."""
import json
from pathlib import Path
import numpy as np
import open3d as o3d
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, cKDTree
from skimage.measure import marching_cubes

ROOT = Path(__file__).parent.parent
OUT = ROOT / "output"  # results, cache and downloaded model; git ignores it
WORK = OUT / "work"
WRIST_MARGIN = 20.0  # mm of forearm kept past the wrist joint
VOXEL = 0.5  # mm, solid mesh detail
FILLED = 1.0  # mm: solid surface farther than this from the scan was filled in, not measured
SMOOTH = 1.25  # mm: Gaussian blur of the distance field, removes splatting noise (0 = off)
GROW = 0.12  # mm the smoothed surface is moved back out: the blur pulls fingers in by about this much
WRIST, KNUCKLE = 0, 9  # MediaPipe keypoints: wrist, middle-finger knuckle


def triangulate(cams, keypoints, j):
    """3D position (mm) of keypoint j seen in many photos, ignoring photos that disagree."""
    K = np.array(cams["K"])
    obs = [(K @ np.array(f["w2c"])[:3], np.array(keypoints[f["name"]][j])) for f in cams["frames"] if f["name"] in keypoints]
    use = range(len(obs))
    for _ in range(3):
        A = np.concatenate([[u * P[2] - P[0], v * P[2] - P[1]] for P, (u, v) in (obs[i] for i in use)])
        X = np.linalg.svd(A)[2][-1]
        X = X[:3] / X[3]
        err = np.array([np.linalg.norm((P @ np.r_[X, 1])[:2] / (P @ np.r_[X, 1])[2] - uv) for P, uv in obs])
        use = np.flatnonzero(err < max(3 * np.median(err), 5.0))
    return X


def wrist_cut(S, cams, keypoints):
    """Point on the cut WRIST_MARGIN mm past the wrist and the forearm direction. The wrist comes from
    triangulating MediaPipe's keypoints; the forearm runs from it toward the centre of the scanned arm (S)."""
    wrist = triangulate(cams, keypoints, WRIST)
    r = np.linalg.norm(S - wrist, axis=1)
    arm = S[(r > 15) & (r < 60) & ((S - wrist) @ (wrist - triangulate(cams, keypoints, KNUCKLE)) > 0)]
    axis = (arm.mean(0) - wrist) / np.linalg.norm(arm.mean(0) - wrist)
    return wrist + WRIST_MARGIN * axis, axis


def count_holes(mesh):
    """Number of open boundary loops."""
    T, n = np.asarray(mesh.triangles), len(mesh.vertices)
    e = np.sort(np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], axis=1)
    edges, uses = np.unique(e, axis=0, return_counts=True)
    edges = edges[uses == 1]
    _, label = connected_components(coo_matrix((np.ones(len(edges)), tuple(edges.T)), shape=(n, n)), directed=False)
    return len(np.unique(label[edges[:, 0]]))


def main_piece(mesh):
    """Drop everything but the largest connected piece (Poisson floaters, marching-cubes specks)."""
    labels, counts, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(labels) != np.argmax(counts))
    mesh.remove_unreferenced_vertices()


def volume(mesh):
    """Signed volume (mm^3); positive when faces wind outward."""
    P = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)]
    return np.einsum("ij,ij->", P[:, 0], np.cross(P[:, 1], P[:, 2])) / 6


def main():
    scan = o3d.io.read_triangle_mesh(str(WORK / "surface.ply"))
    scan.compute_vertex_normals()
    S = np.asarray(scan.vertices)

    # Cut across the forearm WRIST_MARGIN mm past the wrist.
    cams, keypoints = json.load(open(WORK / "cameras.json")), json.load(open(WORK / "keypoints.json"))
    cut, axis = wrist_cut(S, cams, keypoints)

    # Closed surface over the scan. The scanned forearm is an open tube, which Poisson would close with a
    # large balloon, so cut it at the plane and close it with a flat disc of points first.
    side = (S - cut) @ axis
    keep = side < 0
    e1, e2 = np.linalg.svd(axis[None])[2][1:]  # in-plane directions
    ring = (S[np.abs(side) < 1.5] - cut) @ np.c_[e1, e2]
    grid2d = np.stack(np.meshgrid(*[np.arange(a, b, VOXEL) for a, b in zip(ring.min(0), ring.max(0))]), -1).reshape(-1, 2)
    disc = cut + grid2d[Delaunay(ring).find_simplex(grid2d) >= 0] @ np.stack([e1, e2])
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.r_[S[keep], disc]))
    pcd.normals = o3d.utility.Vector3dVector(np.r_[np.asarray(scan.vertex_normals)[keep], np.tile(axis, (len(disc), 1))])
    poisson, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=10)
    main_piece(poisson)

    # Signed distance on a grid around the kept part, intersected with the two cuts: max() = CSG intersection.
    lo, hi = np.r_[S[keep], disc].min(0) - 5, np.r_[S[keep], disc].max(0) + 5
    grid = np.stack(np.meshgrid(*[np.arange(a, b, VOXEL, dtype=np.float32) for a, b in zip(lo, hi)], indexing="ij"), -1)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(poisson))
    sdf = scene.compute_signed_distance(o3d.core.Tensor(grid.reshape(-1, 3)), nsamples=5).numpy().reshape(grid.shape[:3])
    sdf = gaussian_filter(sdf, SMOOTH / VOXEL) - GROW  # before the cuts, so they stay crisp
    sdf = np.maximum.reduce([sdf, (grid - cut) @ axis + 1.0, -grid[..., 2]])  # cut 1 mm inside the disc: crisp cap
    sdf[[0, -1]] = sdf[:, [0, -1]] = sdf[:, :, [0, -1]] = VOXEL  # outside along the grid edge -> closed surface
    near = np.abs(sdf) < 0.01  # surface (almost) on a grid node -> vertices too close to survive file export
    sdf[near] = np.where(sdf[near] < 0, -0.01, 0.01)
    verts, faces, _, _ = marching_cubes(sdf, 0.0, spacing=(VOXEL,) * 3, gradient_direction="ascent")
    solid = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts + lo), o3d.utility.Vector3iVector(faces))
    main_piece(solid)
    if volume(solid) < 0:
        solid.triangles = o3d.utility.Vector3iVector(np.asarray(solid.triangles)[:, ::-1])

    # Colour from the nearest scanned point; report what is measured, filled in, or a flat cut.
    V, T = np.asarray(solid.vertices), np.asarray(solid.triangles)
    _, nearest = cKDTree(S).query(V)
    solid.vertex_colors = o3d.utility.Vector3dVector(np.asarray(scan.vertex_colors)[nearest])
    solid.compute_vertex_normals()
    P = V[T]
    area = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2
    c = P.mean(1)
    on_cut = (np.abs((c - cut) @ axis + 1.0) < VOXEL) | (c[:, 2] < VOXEL)
    gap = o3d.t.geometry.RaycastingScene()
    gap.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(scan))
    filled = ~on_cut & (gap.compute_distance(o3d.core.Tensor(c.astype(np.float32))).numpy() > FILLED)

    for ext in ("ply", "obj", "stl"):  # ply/obj keep vertex colour; stl is geometry only
        o3d.io.write_triangle_mesh(str(OUT / f"hand.{ext}"), solid)
    o3d.io.write_triangle_mesh(str(OUT / "hand_scan.ply"), scan)
    bb = solid.get_axis_aligned_bounding_box().get_extent()
    closed = solid.is_edge_manifold(allow_boundary_edges=False) and solid.is_vertex_manifold()
    print(f"scan: {count_holes(scan)} holes -> solid: {count_holes(solid)} holes, watertight={closed}, "
          f"volume {volume(solid) / 1000:.0f} cm3, {len(T)} triangles, {bb[0]:.0f} x {bb[1]:.0f} x {bb[2]:.0f} mm")
    print(f"surface: {1 - (area[filled].sum() + area[on_cut].sum()) / area.sum():.0%} measured, "
          f"{area[filled].sum() / area.sum():.0%} filled in, {area[on_cut].sum() / area.sum():.0%} flat cuts")


if __name__ == "__main__":
    main()
