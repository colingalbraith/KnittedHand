"""Hand mesh -> tree of tubes with their girths: the merge tree of geodesic height from the
wrist (fingertips are maxima, webs are saddles), simplified by persistence."""
from __future__ import annotations

from dataclasses import dataclass, field

import fast_simplification
import igl
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import trimesh


@dataclass
class Node:
    id: int
    kind: str                # "tip" | "saddle" | "root"
    height: float            # geodesic height from the wrist, mm
    vertex: int
    children: list[int] = field(default_factory=list)
    parent: int | None = None
    order: int = -1          # tips: 0 (thumb side) .. n - 1


@dataclass
class Arc:
    """The tube between a node and its parent: girth sampled by height."""
    h_lo: float
    h_hi: float
    heights: np.ndarray      # mm from the wrist, ascending
    circumference: np.ndarray  # mm

    @property
    def length(self) -> float:
        return self.h_hi - self.h_lo


@dataclass
class Analysis:
    nodes: list[Node]
    arcs: dict[int, Arc]

    @property
    def root(self) -> Node:
        return next(n for n in self.nodes if n.kind == "root")


def load(path: str, units_to_mm: float = 1.0, vertices: int = 8000):
    """Watertight mesh in mm, cleaned and decimated to about `vertices` vertices."""
    m = trimesh.load(path, process=False, force="mesh")
    V, F = clean(np.asarray(m.vertices, float) * units_to_mm, np.asarray(m.faces, np.int64))
    return decimate(V, F, vertices)


def clean(V, F):
    """Merge duplicate vertices, drop degenerate faces, keep the largest component."""
    m = trimesh.Trimesh(V, F, process=False)
    m.merge_vertices(digits_vertex=6)
    F, V = np.asarray(m.faces), np.asarray(m.vertices)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    F = F[np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) > 1e-12]
    n = len(V)
    A = sp.coo_matrix((np.ones(len(F) * 3), (F.ravel(), np.roll(F, -1, axis=1).ravel())), shape=(n, n))
    lab = csgraph.connected_components(A, directed=False)[1][F[:, 0]]
    F = F[lab == np.bincount(lab).argmax()]
    used = np.zeros(n, bool)
    used[F.ravel()] = True
    idx = -np.ones(n, np.int64)
    idx[used] = np.arange(used.sum())
    return V[used], idx[F]


def decimate(V, F, target_vertices: int):
    if len(V) <= target_vertices or len(F) <= 2 * target_vertices:
        return V.copy(), F.copy()
    Vd, Fd = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32),
                                          target_reduction=1.0 - 2 * target_vertices / len(F))
    return clean(np.asarray(Vd, float), np.asarray(Fd, np.int64))


def adjacency(n: int, F) -> sp.csr_matrix:
    e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    A = sp.coo_matrix((np.ones(len(e), bool), (e[:, 0], e[:, 1])), shape=(n, n))
    return (A + A.T).tocsr()


def find_wrist(V, F, trim: float = 12.0, flip: bool = False):
    """Vertices within `trim` mm of the wrist (the wider end of the long axis), and the hand's frame."""
    tri = V[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    cen = tri.mean(axis=1)
    origin = (cen * area[:, None]).sum(0) / area.sum()
    axis, lateral, normal = np.linalg.svd((cen - origin) * np.sqrt(area)[:, None], full_matrices=False)[2]
    t = (V - origin) @ axis
    L = np.ptp(t)

    def end_section(sign):
        tt = sign * t
        m = (tt > tt.min() + 0.03 * L) & (tt < tt.min() + 0.09 * L)
        if m.sum() < 4:
            return 0.0
        Q = V[m] - origin
        return float(np.ptp(Q @ lateral) * np.ptp(Q @ normal))

    if (end_section(-1.0) > end_section(1.0)) != flip:
        axis, t = -axis, -t
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    unit = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    cap = (((V[F].mean(1) - origin) @ axis) < t.min() + 0.08 * L) & (unit @ (-axis) > 0.75)
    if cap.sum() >= 3:
        n_cap = -fn[cap].sum(0)
        n_cap /= np.linalg.norm(n_cap)
        if n_cap @ axis > 0.7:
            axis = n_cap
    t = (V - origin) @ axis
    normal = normal - (normal @ axis) * axis
    normal /= np.linalg.norm(normal)
    lateral = np.cross(normal, axis)
    lateral /= np.linalg.norm(lateral)
    return t <= t.min() + trim, {"origin": origin, "axis": axis, "lateral": lateral}


def geodesic_height(V, F, wrist):
    """Exact geodesic distance of every vertex from the wrist line (0 on the wrist)."""
    A = adjacency(len(V), F)
    rim = np.flatnonzero(wrist & (A @ (~wrist).astype(float) > 0))      # wrist vertices next to the hand
    if len(rim) == 0:
        raise ValueError("no wrist found: check --units and --flip")
    d = np.asarray(igl.exact_geodesic(np.ascontiguousarray(V, float), np.ascontiguousarray(F, np.int64),
                                      VS=rim.astype(np.int64), VT=np.arange(len(V), dtype=np.int64)), float).copy()
    d[wrist] = 0.0
    return np.maximum(d, 0.0)


def _find(p, i):
    r = i
    while p[r] != r:
        r = p[r]
    while p[i] != r:
        p[i], i = r, p[i]
    return r


def merge_tree(d, F, active, min_persistence: float):
    """Persistence-simplified merge tree of d: (nodes, label[v] = node id of v's arc or -1)."""
    n = len(d)
    A = adjacency(n, F)
    nbrs = lambda v: A.indices[A.indptr[v]: A.indptr[v + 1]]
    order = np.argsort(-d, kind="stable")
    order = order[active[order]]

    # pass 1: persistence of every maximum (elder rule)
    p = -np.ones(n, np.int64)
    maxval, maxvert, pers = {}, {}, {}
    for v in order:
        roots = {_find(p, u) for u in nbrs(v) if p[u] >= 0}
        p[v] = v
        if not roots:
            maxval[v], maxvert[v] = d[v], v
            continue
        rs = sorted(roots, key=lambda r: -maxval[r])
        for r in rs[1:]:
            pers[maxvert[r]] = maxval[r] - d[v]
            p[r] = rs[0]
        p[v] = rs[0]
    for r in {_find(p, v) for v in order}:
        pers[maxvert[r]] = np.inf
    significant = {v for v, x in pers.items() if x >= min_persistence}

    # pass 2: the tree over significant maxima only
    p = -np.ones(n, np.int64)
    nodes, label, top, members = [], -np.ones(n, np.int64), {}, {}

    def new(kind, height, vertex):
        nodes.append(Node(len(nodes), kind, float(height), int(vertex)))
        return nodes[-1].id

    for v in order:
        roots = {_find(p, u) for u in nbrs(v) if p[u] >= 0}
        p[v] = v
        if not roots:
            if v in significant:
                top[v] = label[v] = new("tip", d[v], v)
            else:
                top[v], members[v] = None, [v]
            continue
        labelled = [r for r in roots if top[r] is not None]
        loose = [r for r in roots if top[r] is None]
        keep = labelled[0] if labelled else loose[0]
        if len(labelled) >= 2:
            new_top = new("saddle", d[v], v)
            for r in labelled:
                nodes[new_top].children.append(top[r])
                nodes[top[r]].parent = new_top
        else:
            new_top = top[keep] if labelled else None
        pending = [v]
        for r in loose:
            pending.extend(members.pop(r, []))
        for r in roots:
            if r != keep:
                p[r] = keep
                top.pop(r, None)
        p[v] = keep
        top[keep] = new_top
        if new_top is None:
            members[keep] = pending
        else:
            label[pending] = new_top

    root = new("root", 0.0, -1)
    for r in {_find(p, v) for v in order}:
        if top.get(r) is not None:
            nodes[root].children.append(top[r])
            nodes[top[r]].parent = root
    return nodes, label


def collapse_close_saddles(nodes, label, tol: float):
    """Merge a saddle into its parent saddle when their heights differ by less than tol."""
    changed = True
    while changed:
        changed = False
        for n in nodes:
            if n.kind == "saddle" and n.parent is not None and nodes[n.parent].kind == "saddle" \
                    and n.height - nodes[n.parent].height < tol:
                pa = nodes[n.parent]
                i = pa.children.index(n.id)
                pa.children[i: i + 1] = n.children
                for c in n.children:
                    nodes[c].parent = pa.id
                label[label == n.id] = pa.id
                n.kind, n.children, n.parent = "dead", [], None
                changed = True
                break
    out = [n for n in nodes if n.kind != "dead"]
    remap = {n.id: i for i, n in enumerate(out)}
    for n in out:
        n.id = remap[n.id]
        n.children = [remap[c] for c in n.children]
        n.parent = remap[n.parent] if n.parent is not None else None
    lut = -np.ones(len(nodes) + 1, np.int64)
    for a, b in remap.items():
        lut[a] = b
    return out, np.where(label >= 0, lut[label], -1)


def order_tips(nodes, label, V, frame):
    """Number the tips across the hand, thumb side first, and sort every node's children so."""
    tips = [n for n in nodes if n.kind == "tip"]
    pts = lambda t: V[label == t.id] if (label == t.id).any() else V[[t.vertex]]
    lat = {t.id: float(((pts(t) - frame["origin"]) @ frame["lateral"]).mean()) for t in tips}
    ordered = sorted(tips, key=lambda t: lat[t.id])
    # the finger that joins lowest is the thumb when it sits at an end: put it first
    if len(ordered) >= 2:
        lowest = min(tips, key=lambda t: nodes[t.parent].height)
        if ordered[-1].id == lowest.id and ordered[0].id != lowest.id:
            ordered.reverse()
    for i, t in enumerate(ordered):
        t.order = i

    def span(i):
        n = nodes[i]
        return [n.order] if n.kind == "tip" else [o for c in n.children for o in span(c)]

    for n in nodes:
        if n.kind in ("saddle", "root") and n.children:
            n.children.sort(key=lambda c: min(span(c)))


def girths(V, F, d, label, nodes, step: float = 1.0):
    """Circumference of every arc's level set on a height grid (one row per node)."""
    height = np.array([n.height for n in nodes])
    parent = np.array([n.parent if n.parent is not None else n.id for n in nodes])
    parent_h = height[parent]
    parent_h[[n.id for n in nodes if n.kind == "root"]] = -np.inf
    dF = d[F]
    fmax, fmin = dF.max(1), dF.min(1)
    flabel = label[F[np.arange(len(F)), dF.argmax(1)]]
    levels = np.arange(step / 2, float(d.max()), step)
    circ = np.zeros((len(nodes), len(levels)))
    ei, ej = np.array([0, 1, 2]), np.array([1, 2, 0])
    for k, h in enumerate(levels):
        m = (fmin < h) & (fmax >= h) & (flabel >= 0)
        if not m.any():
            continue
        f, df, lab = F[m], dF[m], flabel[m].copy()
        for _ in range(len(nodes) + 1):          # a face above its arc's top belongs to the parent arc
            bad = parent_h[lab] >= h
            if not bad.any():
                break
            lab[bad] = parent[lab[bad]]
        below = df < h
        cross = below[:, ei] != below[:, ej]
        di, dj = df[:, ei], df[:, ej]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(cross, (h - di) / (dj - di), 0.0)
        P = V[f[:, ei]] + t[..., None] * (V[f[:, ej]] - V[f[:, ei]])
        idx = np.argsort(~cross, axis=1, kind="stable")[:, :2]
        seg = np.linalg.norm(P[np.arange(len(f)), idx[:, 1]] - P[np.arange(len(f)), idx[:, 0]], axis=1)
        circ[:, k] = np.bincount(lab, weights=seg, minlength=len(nodes))
    return levels, circ


def _median5(x):
    if len(x) < 3:
        return x
    return np.median(np.lib.stride_tricks.sliding_window_view(np.pad(x, 2, mode="edge"), 5), axis=1)


def analyze(V, F, wrist_trim: float = 12.0, min_digit_len: float = 12.0, saddle_tol: float = 4.0,
            flip: bool = False) -> Analysis:
    """The hand's tube tree and girths (mesh in mm)."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    wrist, frame = find_wrist(V, F, wrist_trim, flip)
    d = geodesic_height(V, F, wrist)
    nodes, label = merge_tree(d, F, ~wrist, min_digit_len)
    nodes, label = collapse_close_saddles(nodes, label, saddle_tol)
    order_tips(nodes, label, V, frame)
    levels, circ = girths(V, F, d, label, nodes)
    arcs = {}
    for n in nodes:
        if n.kind != "root":
            h_lo = nodes[n.parent].height if n.parent is not None else 0.0
            m = (levels > h_lo) & (levels <= n.height) & (circ[n.id] > 0)
            arcs[n.id] = Arc(float(h_lo), float(n.height), levels[m], _median5(circ[n.id][m]))
    return Analysis(nodes, arcs)
