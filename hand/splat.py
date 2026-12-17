"""Stage 3: 2D Gaussian Splatting of the masked hand, then TSDF fusion of rendered depth -> scanned surface (mm)."""
import json
import math
from pathlib import Path
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization_2dgs
from gsplat.strategy import DefaultStrategy

ROOT = Path(__file__).parent.parent
OUT = ROOT / "output"  # results, cache and downloaded model; git ignores it
WORK, ITERS, dev = OUT / "work", 15_000, "cuda"
KEEP, VOXEL = 260.0, 0.75  # mm: size of the cube kept around the hand (sets how much forearm), mesh detail
torch.manual_seed(0)

# ---------------- data (board frame: mm, board at z=0) ----------------
cams = json.load(open(WORK / "cameras.json"))
W, H = cams["width"], cams["height"]
K = torch.tensor(cams["K"], dtype=torch.float32, device=dev)
views = [f["name"] for f in cams["frames"]]
viewmats = torch.tensor([f["w2c"] for f in cams["frames"]], dtype=torch.float32, device=dev)
rgbs = torch.stack([torch.from_numpy(np.array(Image.open(WORK / "images" / n))) for n in views]).to(dev)
masks = torch.stack([torch.from_numpy(np.array(Image.open(WORK / "masks" / (Path(n).stem + ".png"))) > 127)
                     for n in views]).to(dev)

# Train in normalized units (cameras at distance ~1) so the usual 3DGS hyper-parameters apply.
centres = torch.linalg.inv(viewmats)[:, :3, 3]
radius = centres.norm(dim=1).max().item()
vm_n = viewmats.clone()
vm_n[:, :3, 3] /= radius

# Training renders only each view's hand: its mask's bounding box plus a margin, about a third of the pixels (~3.5x
# faster). Outside it the target is plain background, which adds next to nothing to the loss.
CROP_MARGIN = 48  # px
boxes = []
for m in masks:
    ys, xs = torch.nonzero(m, as_tuple=True)
    if len(xs) == 0:
        boxes.append((0, 0, W, H))
        continue
    x0, x1 = max(xs.min().item() - CROP_MARGIN, 0), min(xs.max().item() + CROP_MARGIN + 1, W)
    y0, y1 = max(ys.min().item() - CROP_MARGIN, 0), min(ys.max().item() + CROP_MARGIN + 1, H)
    boxes.append((x0, y0, x1 - x0, y1 - y0))


def visual_hull(step=3.0, min_views=20):
    """Voxel centres (mm) inside every mask that sees them -> initial Gaussian positions."""
    lo = (*centres[:, :2].min(0).values.tolist(), 0.0)  # search inside the camera ring, above the board
    hi = (*centres[:, :2].max(0).values.tolist(), radius)
    axes = [torch.arange(l, h, step, device=dev) for l, h in zip(lo, hi)]
    pts = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    keep = torch.ones(len(pts), dtype=torch.bool, device=dev)
    seen = torch.zeros(len(pts), dtype=torch.int32, device=dev)
    for vm, m in zip(viewmats, masks):
        pc = pts @ vm[:3, :3].T + vm[:3, 3]
        uv = pc @ K.T
        u, v = (uv[:, 0] / uv[:, 2]).long(), (uv[:, 1] / uv[:, 2]).long()
        inside = (pc[:, 2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        keep &= ~inside | m[v.clamp(0, H - 1), u.clamp(0, W - 1)]
        seen += inside
    return pts[keep & (seen >= min_views)]


def ssim(a, b, k=11):
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    blur = lambda x: F.avg_pool2d(x, k, 1, k // 2)
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma ** 2, blur(b * b) - mb ** 2, blur(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * ma * mb + c1) * (2 * cov + c2) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))).mean()


def render(params, i, sh_degree=3, bg=None, box=None):
    """Render view i, or just its box (x0, y0, width, height) of the frame."""
    x0, y0, w, h = box or (0, 0, W, H)
    Ki = K.clone()
    Ki[0, 2] -= x0
    Ki[1, 2] -= y0
    colors = torch.cat([params["sh0"], params["shN"]], 1)
    rgb, alpha, normals, surf_normals, distort, median, info = rasterization_2dgs(
        params["means"], params["quats"], params["scales"].exp(), params["opacities"].sigmoid(), colors,
        vm_n[i:i + 1], Ki[None], w, h, sh_degree=sh_degree, backgrounds=None if bg is None else bg[None],
        distloss=True, render_mode="RGB+ED")
    info["width"], info["height"] = W, H  # densification normalises gradients by the full frame, crop or not
    return rgb[0, ..., :3], alpha[0], normals[0], surf_normals[0], distort[0], median[0, ..., 0], info


# ---------------- train ----------------
ckpt = WORK / "splat.pt"
if ckpt.exists():
    params = torch.load(ckpt)
else:
    pts = visual_hull() / radius
    n = len(pts)
    print(f"init {n} Gaussians from visual hull")
    params = torch.nn.ParameterDict({
        "means": pts,
        "scales": torch.full((n, 3), math.log(3.0 / radius), device=dev),
        "quats": torch.rand(n, 4, device=dev),
        "opacities": torch.logit(torch.full((n,), 0.1, device=dev)),
        "sh0": torch.zeros(n, 1, 3, device=dev),
        "shN": torch.zeros(n, 15, 3, device=dev),
    })
    lrs = dict(means=1.6e-4, scales=5e-3, quats=1e-3, opacities=5e-2, sh0=2.5e-3, shN=2.5e-3 / 20)
    opts = {k: torch.optim.Adam([params[k]], lr=lr, eps=1e-15) for k, lr in lrs.items()}
    sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1 / ITERS))
    strategy = DefaultStrategy(key_for_gradient="gradient_2dgs", refine_stop_iter=ITERS // 2)
    strategy.check_sanity(params, opts)
    state = strategy.initialize_state(scene_scale=1.0)

    for step in range(ITERS):
        i = torch.randint(len(views), (1,)).item()
        bg = torch.rand(3, device=dev)  # random background forces alpha to match the mask
        x0, y0, w, h = boxes[i]
        rgb, alpha, normals, surf_normals, distort, _, info = render(params, i, min(step // 1000, 3), bg, boxes[i])
        m = masks[i, y0:y0 + h, x0:x0 + w, None].float()
        gt = rgbs[i, y0:y0 + h, x0:x0 + w].float() / 255 * m + bg * (1 - m)
        s = w * h / (W * H)  # weigh pixels as a full-frame mean would
        loss = s * (0.8 * (rgb - gt).abs().mean() + 0.2 * (1 - ssim(rgb, gt)) + (alpha - m).abs().mean())
        if step > 3000:
            loss = loss + s * 1e-2 * distort.mean()
        if step > 7000:
            loss = loss + s * 5e-2 * (alpha * (1 - (normals * surf_normals).sum(-1, keepdim=True))).mean()

        strategy.step_pre_backward(params, opts, state, step, info)
        loss.backward()
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()
        strategy.step_post_backward(params, opts, state, step, info, packed=False)
        if step % 1000 == 0:
            psnr = -10 * torch.log10(((rgb - gt) ** 2).mean())
            print(f"step {step:5d}  loss {loss.item():.4f}  psnr {psnr.item():.2f}  gaussians {len(params['means'])}")
    torch.save(params, ckpt)

# ---------------- mesh: fuse rendered median depth (mm) inside the masks ----------------
# The fused cube is also the crop: KEEP mm wide, centred on where the fingertips meet the board
# (the lowest 1% of opaque Gaussians), from the board upward.
pts = (params["means"] * radius).detach()[params["opacities"].sigmoid() > 0.5]
contact = pts[pts[:, 2] <= pts[:, 2].quantile(0.01), :2].mean(0).tolist()
# (UniformTSDFVolume: the scalable one returns an empty mesh in Open3D 0.20 on Windows.)
vol = o3d.pipelines.integration.UniformTSDFVolume(
    length=KEEP, resolution=int(KEEP / VOXEL), sdf_trunc=4 * VOXEL,
    color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    origin=np.array([contact[0] - KEEP / 2, contact[1] - KEEP / 2, -2.0]))
fx, fy, cx, cy = K[0, 0].item(), K[1, 1].item(), K[0, 2].item(), K[1, 2].item()
intr = o3d.camera.PinholeCameraIntrinsic(W, H, fx, fy, cx, cy)
erode = lambda m: -F.max_pool2d(-m[None, None].float(), 7, 1, 3)[0, 0] > 0.5  # shrink mask 3 px
with torch.no_grad():
    for i in range(len(views)):
        _, alpha, *_, depth, _ = render(params, i)
        depth = depth * radius
        depth[~(erode(masks[i]) & (alpha[..., 0] > 0.5))] = 0
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgbs[i].cpu().numpy()), o3d.geometry.Image(depth.cpu().numpy()),
            depth_scale=1.0, depth_trunc=5000.0, convert_rgb_to_intensity=False)
        vol.integrate(rgbd, intr, viewmats[i].cpu().numpy().astype(np.float64))

mesh = vol.extract_triangle_mesh()
labels, counts, _ = mesh.cluster_connected_triangles()
mesh.remove_triangles_by_mask(np.asarray(labels) != np.argmax(counts))  # keep the largest piece
mesh.remove_unreferenced_vertices()
mesh.compute_vertex_normals()
o3d.io.write_triangle_mesh(str(WORK / "surface.ply"), mesh)
bb = mesh.get_axis_aligned_bounding_box().get_extent()
print(f"scanned surface: {len(mesh.triangles)} triangles, extent {bb[0]:.0f} x {bb[1]:.0f} x {bb[2]:.0f} mm")
