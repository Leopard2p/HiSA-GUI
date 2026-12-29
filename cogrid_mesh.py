import math


def _graded_n(span: float, dx0: float, ratio: float, n_min: int = 5, n_max: int = 80) -> int:
    if ratio <= 1.01:
        return max(n_min, min(n_max, int(round(span / max(dx0, 1e-6)))))
    dx_avg = dx0 * (ratio - 1.0) / math.log(ratio)
    return max(n_min, min(n_max, int(round(span / max(dx_avg, 1e-6)))))


def compute_cogrid_params(
    xmin: float, xmax: float, x_nose: float, x_tail: float,
    char_len: float, obj_r: float, domain_scale: float, base_dx: float, nx: int,
    upstream_L: float = 1.0, shoulder_L: float = 0.35,
    radial_grading: float = 3.0, axial_grading: float = 3.0,
) -> dict:
    xmin_co = max(xmin, x_nose - upstream_L * char_len)
    r_max = max(obj_r * 3.0, 0.4 * domain_scale * char_len)
    c = 0.35 * r_max  # 直交コア半幅を全断面で固定 (対角半径=0.495*r_max)
    dom_len = max(xmax - xmin_co, 1e-4)
    x_mid = min(xmax - 0.25 * dom_len, max(xmin_co + 0.4 * char_len, x_nose + shoulder_L * char_len))
    l_dome = max(x_mid - xmin_co, 1e-4)
    r_in = max(0.68 * r_max, r_max - 0.5 * l_dome * 1.25)
    nt = max(8, min(60, int(round((2.0 * c) / base_dx))))
    nr = _graded_n(r_max - c, base_dx, radial_grading, n_min=6, n_max=60)
    nx_dome = max(4, min(60, int(round(l_dome / base_dx))))
    nx_cyl = _graded_n(xmax - x_mid, base_dx, axial_grading, n_min=6, n_max=80)
    return dict(
        xmin=xmin_co, r_max=r_max, r_in=r_in, x_mid=x_mid, c=c,
        nt=nt, nr=nr, nx_dome=nx_dome, nx_cyl=nx_cyl,
        radial_grading=radial_grading, axial_grading=axial_grading,
    )


def dome_radius(s: float, r_in: float, r_max: float) -> float:
    return r_in + (r_max - r_in) * (2.0 * s - s * s)


def _fmt_verts(verts) -> str:
    return "\n".join(f"    ({x:.6f} {y:.6f} {z:.6f})" for x, y, z in verts)


def _poly(a: int, b: int, pts) -> str:
    body = " ".join(f"({x:.6f} {y:.6f} {z:.6f})" for x, y, z in pts)
    return f"    polyLine {a} {b} ( {body} )"


def generate_cogrid_blockmesh(
    xmin: float, x_mid: float, xmax: float, yc: float, zc: float, r_in: float, r_max: float,
    nx_dome: int, nx_cyl: int, nt: int, nr: int, n_seg: int = 12,
    radial_grading: float = 3.0, axial_grading: float = 3.0,
) -> str:
    """外周のみC-O型(一定直交コア+放物面ドーム+径/軸方向grading) 10ブロック"""
    c, gr, gx_cyl = 0.35 * r_max, max(1.0, float(radial_grading)), max(1.0, float(axial_grading))
    inv_gr = 1.0 / gr
    verts, edges = [], []
    for k, (x, r) in enumerate([(xmin, r_in), (x_mid, r_max), (xmax, r_max)]):
        r45, o = r / math.sqrt(2.0), 8 * k
        verts += [(x, yc - c, zc - c), (x, yc + c, zc - c), (x, yc + c, zc + c), (x, yc - c, zc + c),
                  (x, yc - r45, zc - r45), (x, yc + r45, zc - r45), (x, yc + r45, zc + r45), (x, yc - r45, zc + r45)]
        edges += [f"    arc {o+4} {o+5} ({x:.6f} {yc:.6f} {zc - r:.6f})", f"    arc {o+5} {o+6} ({x:.6f} {yc + r:.6f} {zc:.6f})",
                  f"    arc {o+6} {o+7} ({x:.6f} {yc:.6f} {zc + r:.6f})", f"    arc {o+7} {o+4} ({x:.6f} {yc - r:.6f} {zc:.6f})"]
    ss = [i / (n_seg + 1) for i in range(1, n_seg + 1)]
    for idx, (sy, sz) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)]):
        pts = [(xmin + (x_mid - xmin) * s, yc + sy * dome_radius(s, r_in, r_max) / math.sqrt(2.0), zc + sz * dome_radius(s, r_in, r_max) / math.sqrt(2.0)) for s in ss]
        edges.append(_poly(4 + idx, 12 + idx, pts))
    blocks, outer_faces = [], []
    for o, nx_z, gx in [(0, nx_dome, 1.0), (8, nx_cyl, gx_cyl)]:
        blocks += [
            f"    hex ({o+0} {o+1} {o+2} {o+3} {o+8} {o+9} {o+10} {o+11}) ({nt} {nt} {nx_z}) simpleGrading (1 1 {gx:.4f})",
            f"    hex ({o+4} {o+5} {o+1} {o+0} {o+12} {o+13} {o+9} {o+8}) ({nt} {nr} {nx_z}) simpleGrading (1 {inv_gr:.4f} {gx:.4f})",
            f"    hex ({o+5} {o+6} {o+2} {o+1} {o+13} {o+14} {o+10} {o+9}) ({nt} {nr} {nx_z}) simpleGrading (1 {inv_gr:.4f} {gx:.4f})",
            f"    hex ({o+6} {o+7} {o+3} {o+2} {o+14} {o+15} {o+11} {o+10}) ({nt} {nr} {nx_z}) simpleGrading (1 {inv_gr:.4f} {gx:.4f})",
            f"    hex ({o+7} {o+4} {o+0} {o+3} {o+15} {o+12} {o+8} {o+11}) ({nt} {nr} {nx_z}) simpleGrading (1 {inv_gr:.4f} {gx:.4f})",
        ]
        outer_faces += [f"            ({o+4} {o+5} {o+13} {o+12})", f"            ({o+5} {o+6} {o+14} {o+13})", f"            ({o+6} {o+7} {o+15} {o+14})", f"            ({o+7} {o+4} {o+12} {o+15})"]
    inlet = ["            (0 3 2 1)", "            (4 0 1 5)", "            (5 1 2 6)", "            (6 2 3 7)", "            (7 3 0 4)"]
    outlet = ["            (16 17 18 19)", "            (20 21 17 16)", "            (21 22 18 17)", "            (22 23 19 18)", "            (23 20 16 19)"]
    return ("FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      blockMeshDict;\n}\n\n"
            f"scale 1;\n\nvertices\n(\n{_fmt_verts(verts)}\n);\n\nedges\n(\n" + "\n".join(edges) + "\n);\n\n"
            "blocks\n(\n" + "\n".join(blocks) + "\n);\n\n"
            "boundary\n(\n    farfield\n    {\n        type patch;\n        faces\n        (\n"
            + "\n".join(inlet + outlet + outer_faces) + "\n        );\n    }\n);\n")


def generate_half_cogrid_blockmesh(
    xmin: float, x_mid: float, xmax: float, yc: float, zc: float, r_in: float, r_max: float,
    nx_dome: int, nx_cyl: int, nt: int, nr: int, n_seg: int = 12,
    radial_grading: float = 3.0, axial_grading: float = 3.0,
) -> str:
    """半周C-O型(Z>=zc 対称 / 一定直交コア+放物面ドーム+径/軸方向grading) 8ブロック"""
    c, nt_half = 0.35 * r_max, max(4, nt // 2)
    gr, gx_cyl = max(1.0, float(radial_grading)), max(1.0, float(axial_grading))
    inv_gr = 1.0 / gr
    ang_a, ang_b = math.radians(157.5), math.radians(22.5)
    verts, edges = [], []
    for k, (x, r) in enumerate([(xmin, r_in), (x_mid, r_max), (xmax, r_max)]):
        r45, o = r / math.sqrt(2.0), 8 * k
        verts += [(x, yc - c, zc), (x, yc + c, zc), (x, yc + c, zc + c), (x, yc - c, zc + c),
                  (x, yc - r, zc), (x, yc - r45, zc + r45), (x, yc + r45, zc + r45), (x, yc + r, zc)]
        edges += [f"    arc {o+4} {o+5} ({x:.6f} {yc + r * math.cos(ang_a):.6f} {zc + r * math.sin(ang_a):.6f})",
                  f"    arc {o+5} {o+6} ({x:.6f} {yc:.6f} {zc + r:.6f})",
                  f"    arc {o+6} {o+7} ({x:.6f} {yc + r * math.cos(ang_b):.6f} {zc + r * math.sin(ang_b):.6f})"]
    ss = [i / (n_seg + 1) for i in range(1, n_seg + 1)]
    r_vals, x_vals = [dome_radius(s, r_in, r_max) for s in ss], [xmin + (x_mid - xmin) * s for s in ss]
    edges += [_poly(4, 12, [(x, yc - r, zc) for x, r in zip(x_vals, r_vals)]),
              _poly(5, 13, [(x, yc - r / math.sqrt(2.0), zc + r / math.sqrt(2.0)) for x, r in zip(x_vals, r_vals)]),
              _poly(6, 14, [(x, yc + r / math.sqrt(2.0), zc + r / math.sqrt(2.0)) for x, r in zip(x_vals, r_vals)]),
              _poly(7, 15, [(x, yc + r, zc) for x, r in zip(x_vals, r_vals)])]
    blocks, sym_faces, outer_faces = [], [], []
    for o, nx_z, gx in [(0, nx_dome, 1.0), (8, nx_cyl, gx_cyl)]:
        blocks += [
            f"    hex ({o+0} {o+1} {o+2} {o+3} {o+8} {o+9} {o+10} {o+11}) ({nt} {nt_half} {nx_z}) simpleGrading (1 1 {gx:.4f})",
            f"    hex ({o+3} {o+5} {o+4} {o+0} {o+11} {o+13} {o+12} {o+8}) ({nr} {nt_half} {nx_z}) simpleGrading ({gr:.8f} 1 {gx:.8f})",
            f"    hex ({o+3} {o+2} {o+6} {o+5} {o+11} {o+10} {o+14} {o+13}) ({nt} {nr} {nx_z}) simpleGrading (1 {gr:.8f} {gx:.8f})",
            f"    hex ({o+1} {o+7} {o+6} {o+2} {o+9} {o+15} {o+14} {o+10}) ({nr} {nt_half} {nx_z}) simpleGrading ({gr:.8f} 1 {gx:.8f})",
        ]
        sym_faces += [f"            ({o+4} {o+0} {o+8} {o+12})", f"            ({o+0} {o+1} {o+9} {o+8})", f"            ({o+1} {o+7} {o+15} {o+9})"]
        outer_faces += [f"            ({o+4} {o+12} {o+13} {o+5})", f"            ({o+5} {o+13} {o+14} {o+6})", f"            ({o+6} {o+14} {o+15} {o+7})"]
    inlet = ["            (0 3 2 1)", "            (4 5 3 0)", "            (3 5 6 2)", "            (1 2 6 7)"]
    outlet = ["            (16 17 18 19)", "            (20 16 19 21)", "            (19 21 22 18)", "            (17 18 22 23)"]
    return ("FoamFile\n{\n    version     2.0;\n    format      ascii;\n    class       dictionary;\n    object      blockMeshDict;\n}\n\n"
            f"scale 1;\n\nvertices\n(\n{_fmt_verts(verts)}\n);\n\nedges\n(\n" + "\n".join(edges) + "\n);\n\n"
            "blocks\n(\n" + "\n".join(blocks) + "\n);\n\n"
            "boundary\n(\n    symPlane\n    {\n        type symmetryPlane;\n        faces\n        (\n"
            + "\n".join(sym_faces) + "\n        );\n    }\n"
            "    farfield\n    {\n        type patch;\n        faces\n        (\n"
            + "\n".join(inlet + outlet + outer_faces) + "\n        );\n    }\n);\n")
