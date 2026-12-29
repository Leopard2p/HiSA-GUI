import os
import signal
from datetime import datetime
import time
import math
import re
import shutil
import subprocess
from pathlib import Path
import numpy as np
from stl import mesh as stl_mesh
import cogrid_mesh


def replace_placeholders_in_dir(target_dir: Path, params: dict[str, str]):
    """ディレクトリ内のテキストファイルに含まれる __KEY__ プレースホルダを一括置換する"""
    target_extensions = {"", ".cfg", ".txt", ".py", ".sh", ".json"}
    skip_dirs = {"triSurface", "polyMesh", "postProcessing", "VTK"}

    for path in target_dir.rglob("*"):
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.is_file() and (
            path.suffix in target_extensions
            or path.parent.name in {"0.org", "system", "constant", "include"}
        ):
            try:
                content = path.read_text(encoding="utf-8")
                updated = content
                for key, val in params.items():
                    updated = updated.replace(f"__{key}__", str(val))
                if updated != content:
                    path.write_text(updated, encoding="utf-8")
            except UnicodeDecodeError:
                pass


def generate_box_blockmesh(
    xmin: float, xmax: float,
    ymin: float, ymax: float,
    zmin: float, zmax: float,
    nx: int, ny: int, nz: int,
) -> str:
    """直方体 (Box) 用の blockMeshDict 文字列を生成する"""
    return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}

scale 1;

vertices
(
    ({xmin:.6f} {ymin:.6f} {zmin:.6f})
    ({xmax:.6f} {ymin:.6f} {zmin:.6f})
    ({xmax:.6f} {ymax:.6f} {zmin:.6f})
    ({xmin:.6f} {ymax:.6f} {zmin:.6f})
    ({xmin:.6f} {ymin:.6f} {zmax:.6f})
    ({xmax:.6f} {ymin:.6f} {zmax:.6f})
    ({xmax:.6f} {ymax:.6f} {zmax:.6f})
    ({xmin:.6f} {ymax:.6f} {zmax:.6f})
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1)
);

boundary
(
    farfield
    {{
        type patch;
        faces
        (
            (0 4 7 3)
            (1 2 6 5)
            (0 1 5 4)
            (3 7 6 2)
            (0 3 2 1)
            (4 5 6 7)
        );
    }}
);
"""


def generate_ogrid_blockmesh(
    xmin: float, xmax: float,
    yc: float, zc: float,
    r_max: float,
    nx: int, nt: int, nr: int,
) -> str:
    """円柱 (5ブロック O-grid / バタフライ格子) 用の blockMeshDict 文字列を生成する"""
    c = 0.35 * r_max          # 中央正方形コアの半幅
    r45 = r_max / math.sqrt(2.0)  # 外周円45度位置の座標オフセット

    # 入り口面 (xmin) と出口面 (xmax) の16頂点
    # 0-3: xmin 内側コア, 4-7: xmin 外周円45度点
    # 8-11: xmax 内側コア, 12-15: xmax 外周円45度点
    verts = [
        (xmin, yc - c, zc - c),      # 0
        (xmin, yc + c, zc - c),      # 1
        (xmin, yc + c, zc + c),      # 2
        (xmin, yc - c, zc + c),      # 3
        (xmin, yc - r45, zc - r45),  # 4
        (xmin, yc + r45, zc - r45),  # 5
        (xmin, yc + r45, zc + r45),  # 6
        (xmin, yc - r45, zc + r45),  # 7
        (xmax, yc - c, zc - c),      # 8
        (xmax, yc + c, zc - c),      # 9
        (xmax, yc + c, zc + c),      # 10
        (xmax, yc - c, zc + c),      # 11
        (xmax, yc - r45, zc - r45),  # 12
        (xmax, yc + r45, zc - r45),  # 13
        (xmax, yc + r45, zc + r45),  # 14
        (xmax, yc - r45, zc + r45),  # 15
    ]
    vert_lines = "\n".join(f"    ({x:.6f} {y:.6f} {z:.6f})" for x, y, z in verts)

    return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}

scale 1;

vertices
(
{vert_lines}
);

edges
(
    arc 4 5   ({xmin:.6f} {yc:.6f} {zc - r_max:.6f})
    arc 5 6   ({xmin:.6f} {yc + r_max:.6f} {zc:.6f})
    arc 6 7   ({xmin:.6f} {yc:.6f} {zc + r_max:.6f})
    arc 7 4   ({xmin:.6f} {yc - r_max:.6f} {zc:.6f})
    arc 12 13 ({xmax:.6f} {yc:.6f} {zc - r_max:.6f})
    arc 13 14 ({xmax:.6f} {yc + r_max:.6f} {zc:.6f})
    arc 14 15 ({xmax:.6f} {yc:.6f} {zc + r_max:.6f})
    arc 15 12 ({xmax:.6f} {yc - r_max:.6f} {zc:.6f})
);

blocks
(
    hex (0 1 2 3 8 9 10 11)     ({nt} {nt} {nx}) simpleGrading (1 1 1)
    hex (4 5 1 0 12 13 9 8)     ({nt} {nr} {nx}) simpleGrading (1 1 1)
    hex (5 6 2 1 13 14 10 9)    ({nt} {nr} {nx}) simpleGrading (1 1 1)
    hex (6 7 3 2 14 15 11 10)   ({nt} {nr} {nx}) simpleGrading (1 1 1)
    hex (7 4 0 3 15 12 8 11)    ({nt} {nr} {nx}) simpleGrading (1 1 1)
);

boundary
(
    farfield
    {{
        type patch;
        faces
        (
            // 入り口面 (xmin)
            (0 3 2 1)
            (4 0 1 5)
            (5 1 2 6)
            (6 2 3 7)
            (7 3 0 4)
            // 出口面 (xmax)
            (8 9 10 11)
            (12 13 9 8)
            (13 14 10 9)
            (14 15 11 10)
            (15 12 8 11)
            // 円筒外周面
            (4 5 13 12)
            (5 6 14 13)
            (6 7 15 14)
            (7 4 12 15)
        );
    }}
);
"""



def generate_half_box_blockmesh(
    xmin: float, xmax: float,
    ymin: float, ymax: float,
    z0: float, zmax: float,
    nx: int, ny: int, nz_half: int,
) -> str:
    """半周直方体 (Box / Z>=z0 対称カット) 用の blockMeshDict 文字列を生成する"""
    return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}

scale 1;

vertices
(
    ({xmin:.6f} {ymin:.6f} {z0:.6f})
    ({xmax:.6f} {ymin:.6f} {z0:.6f})
    ({xmax:.6f} {ymax:.6f} {z0:.6f})
    ({xmin:.6f} {ymax:.6f} {z0:.6f})
    ({xmin:.6f} {ymin:.6f} {zmax:.6f})
    ({xmax:.6f} {ymin:.6f} {zmax:.6f})
    ({xmax:.6f} {ymax:.6f} {zmax:.6f})
    ({xmin:.6f} {ymax:.6f} {zmax:.6f})
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz_half}) simpleGrading (1 1 1)
);

boundary
(
    symPlane
    {{
        type symmetryPlane;
        faces
        (
            (0 3 2 1)
        );
    }}
    farfield
    {{
        type patch;
        faces
        (
            (0 4 7 3)
            (1 2 6 5)
            (0 1 5 4)
            (3 7 6 2)
            (4 5 6 7)
        );
    }}
);
"""


def generate_half_ogrid_blockmesh(
    xmin: float, xmax: float,
    yc: float, zc: float,
    r_max: float,
    nx: int, nt: int, nr: int,
) -> str:
    """半周円柱 (Half O-grid / Z>=zc 対称3ブロック構造) 用の blockMeshDict 文字列を生成する"""
    c = 0.35 * r_max
    r45 = r_max / math.sqrt(2.0)
    nt_half = max(4, nt // 2)

    # Z=zc 対称面上の点を含む 12頂点 × 前後2面 = 24頂点 (重複なし12頂点構成)
    # 0: (yc-c, zc), 1: (yc+c, zc), 2: (yc+c, zc+c), 3: (yc-c, zc+c)
    # 4: (yc-r_max, zc), 5: (yc-r45, zc+r45), 6: (yc+r45, zc+r45), 7: (yc+r_max, zc)
    # 8..15: xmax 側対応点
    verts = [
        (xmin, yc - c, zc),          # 0
        (xmin, yc + c, zc),          # 1
        (xmin, yc + c, zc + c),      # 2
        (xmin, yc - c, zc + c),      # 3
        (xmin, yc - r_max, zc),      # 4
        (xmin, yc - r45, zc + r45),  # 5
        (xmin, yc + r45, zc + r45),  # 6
        (xmin, yc + r_max, zc),      # 7
        (xmax, yc - c, zc),          # 8
        (xmax, yc + c, zc),          # 9
        (xmax, yc + c, zc + c),      # 10
        (xmax, yc - c, zc + c),      # 11
        (xmax, yc - r_max, zc),      # 12
        (xmax, yc - r45, zc + r45),  # 13
        (xmax, yc + r45, zc + r45),  # 14
        (xmax, yc + r_max, zc),      # 15
    ]
    vert_lines = "\n".join(f"    ({x:.6f} {y:.6f} {z:.6f})" for x, y, z in verts)

    # 円弧中点: 4-5 (157.5度), 5-6 (90度頂点), 6-7 (22.5度)
    ang_a = math.radians(157.5)
    ang_b = math.radians(22.5)
    ya, za = yc + r_max * math.cos(ang_a), zc + r_max * math.sin(ang_a)
    yb, zb = yc + r_max * math.cos(ang_b), zc + r_max * math.sin(ang_b)

    return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}

scale 1;

vertices
(
{vert_lines}
);

edges
(
    arc 4 5   ({xmin:.6f} {ya:.6f} {za:.6f})
    arc 5 6   ({xmin:.6f} {yc:.6f} {zc + r_max:.6f})
    arc 6 7   ({xmin:.6f} {yb:.6f} {zb:.6f})
    arc 12 13 ({xmax:.6f} {ya:.6f} {za:.6f})
    arc 13 14 ({xmax:.6f} {yc:.6f} {zc + r_max:.6f})
    arc 14 15 ({xmax:.6f} {yb:.6f} {zb:.6f})
);

blocks
(
    hex (0 1 2 3 8 9 10 11)     ({nt} {nt_half} {nx}) simpleGrading (1 1 1)
    hex (4 0 3 5 12 8 11 13)    ({nr} {nt_half} {nx}) simpleGrading (1 1 1)
    hex (3 2 6 5 11 10 14 13)   ({nt} {nr} {nx}) simpleGrading (1 1 1)
    hex (1 7 6 2 9 15 14 10)    ({nr} {nt_half} {nx}) simpleGrading (1 1 1)
);

boundary
(
    symPlane
    {{
        type symmetryPlane;
        faces
        (
            (4 0 8 12)
            (0 1 9 8)
            (1 7 15 9)
        );
    }}
    farfield
    {{
        type patch;
        faces
        (
            // 入り口面 (xmin)
            (0 3 2 1)
            (4 5 3 0)
            (3 5 6 2)
            (1 2 6 7)
            // 出口面 (xmax)
            (8 9 10 11)
            (12 8 11 13)
            (11 13 14 10)
            (9 10 14 15)
            // 半円筒外周面
            (4 12 13 5)
            (5 13 14 6)
            (6 14 15 7)
        );
    }}
);
"""

def analyze_and_prepare_stl(
    stl_bytes: bytes,
    dest_stl_path: Path,
    blockmesh_dict_path: Path,
    is_mm: bool,
    domain_shape: str,
    domain_scale: float,
    base_dx: float,
    stl_rotation: str = "none",
    half_model: bool = False,
    roll_deg: float = 0.0,
) -> dict:
    """STLを保存・単位変換し、Box または O-grid の blockMeshDict と snappyHexMesh パラメータを生成する"""
    dest_stl_path.parent.mkdir(parents=True, exist_ok=True)
    dest_stl_path.write_bytes(stl_bytes)

    m = stl_mesh.Mesh.from_file(str(dest_stl_path))
    modified = False
    if is_mm:
        m.vectors *= 0.001
        modified = True

    # すべての選択肢が「ノーズを -X（上流向き）へ揃える」回転に変換される
    if stl_rotation == "pos_x_to_neg_x":
        # +X向きのノーズを -X向きへ反転 (Y軸回り 180°)
        m.rotate([0.0, 1.0, 0.0], math.radians(180.0))
        modified = True
    elif stl_rotation == "pos_z_to_neg_x":
        # +Z向き（上向き）のノーズを -X向きへ倒す (Y軸回り -90°)
        m.rotate([0.0, 1.0, 0.0], math.radians(-90.0))
        modified = True
    elif stl_rotation == "neg_z_to_neg_x":
        # -Z向き（下向き）のノーズを -X向きへ倒す (Y軸回り +90°)
        m.rotate([0.0, 1.0, 0.0], math.radians(90.0))
        modified = True
    elif stl_rotation == "pos_y_to_neg_x":
        # +Y向きのノーズを -X向きへ倒す (Z軸回り +90°)
        m.rotate([0.0, 0.0, 1.0], math.radians(90.0))
        modified = True
    elif stl_rotation == "neg_y_to_neg_x":
        # -Y向きのノーズを -X向きへ倒す (Z軸回り -90°)
        m.rotate([0.0, 0.0, 1.0], math.radians(-90.0))
        modified = True
    if abs(roll_deg) > 1e-6:
        # ノーズ向き調整後の機体軸(X軸)まわりにロール回転 (×配置=45°)
        m.rotate([1.0, 0.0, 0.0], math.radians(roll_deg))
        modified = True

    if modified:
        m.update_normals()
        m.save(str(dest_stl_path))

    min_coords = m.min_
    max_coords = m.max_
    sizes = max_coords - min_coords
    char_len = max(float(sizes.max()), 1e-4)

    xmin = float(min_coords[0]) - 0.4 * domain_scale * char_len
    xmax = float(max_coords[0]) + 0.6 * domain_scale * char_len
    yc = 0.5 * float(min_coords[1] + max_coords[1])
    zc = 0.5 * float(min_coords[2] + max_coords[2])

    nx = max(10, min(160, int(round((xmax - xmin) / base_dx))))

    if domain_shape == "cogrid":
        obj_r = 0.5 * math.hypot(float(sizes[1]), float(sizes[2]))
        cg = cogrid_mesh.compute_cogrid_params(xmin, xmax, float(min_coords[0]), float(max_coords[0]), char_len, obj_r, domain_scale, base_dx, nx)
        nx_tot = cg["nx_dome"] + cg["nx_cyl"]
        if half_model:
            bmesh_content = cogrid_mesh.generate_half_cogrid_blockmesh(cg["xmin"], cg["x_mid"], xmax, yc, zc, cg["r_in"], cg["r_max"], cg["nx_dome"], cg["nx_cyl"], cg["nt"], cg["nr"], radial_grading=cg["radial_grading"], axial_grading=cg["axial_grading"])
            base_cells = nx_tot * ((cg["nt"] + 2 * cg["nr"]) * max(4, cg["nt"] // 2) + cg["nt"] * cg["nr"])
            grid_desc = f"Half C-O Z>=zc (nx={cg['nx_dome']}+{cg['nx_cyl']}, nt={cg['nt']}, nr={cg['nr']}, Rin={cg['r_in']:.3f}->R={cg['r_max']:.3f}m)"
            loc_z = zc + 0.1 * cg["r_in"]
        else:
            bmesh_content = cogrid_mesh.generate_cogrid_blockmesh(cg["xmin"], cg["x_mid"], xmax, yc, zc, cg["r_in"], cg["r_max"], cg["nx_dome"], cg["nx_cyl"], cg["nt"], cg["nr"], radial_grading=cg["radial_grading"], axial_grading=cg["axial_grading"])
            base_cells = nx_tot * (cg["nt"] * cg["nt"] + 4 * cg["nt"] * cg["nr"])
            grid_desc = f"C-O dome (nx={cg['nx_dome']}+{cg['nx_cyl']}, nt={cg['nt']}, nr={cg['nr']}, Rin={cg['r_in']:.3f}->R={cg['r_max']:.3f}m)"
            loc_z = zc
        blockmesh_dict_path.write_text(bmesh_content, encoding="utf-8")
        loc_x = cg["xmin"] + 0.05 * (xmax - cg["xmin"])
        loc_y = yc
    elif domain_shape == "ogrid":
        # 円柱 (O-grid) 領域の計算
        obj_r = 0.5 * math.hypot(float(sizes[1]), float(sizes[2]))
        r_max = max(obj_r * 3.0, 0.4 * domain_scale * char_len)
        c = 0.35 * r_max
        nt = max(8, min(60, int(round((2.0 * c) / base_dx))))
        nr = max(8, min(60, int(round((r_max - c) / base_dx))))

        if half_model:
            bmesh_content = generate_half_ogrid_blockmesh(
                xmin=xmin, xmax=xmax, yc=yc, zc=zc, r_max=r_max, nx=nx, nt=nt, nr=nr
            )
            base_cells = (nx * (nt * nt + 4 * nt * nr)) // 2
            grid_desc = f"Half O-grid Z>=zc (nx={nx}, nt={nt}, nr={nr}, R={r_max:.3f}m)"
            loc_z = zc + 0.1 * r_max
        else:
            bmesh_content = generate_ogrid_blockmesh(
                xmin=xmin, xmax=xmax, yc=yc, zc=zc, r_max=r_max, nx=nx, nt=nt, nr=nr
            )
            base_cells = nx * (nt * nt + 4 * nt * nr)
            grid_desc = f"O-grid (nx={nx}, nt={nt}, nr={nr}, R={r_max:.3f}m)"
            loc_z = zc
        blockmesh_dict_path.write_text(bmesh_content, encoding="utf-8")
        loc_x = xmin + 0.05 * (xmax - xmin)
        loc_y = yc
    else:
        # 直方体 (Box) 領域の計算
        ymin = float(min_coords[1]) - 0.4 * domain_scale * char_len
        ymax = float(max_coords[1]) + 0.4 * domain_scale * char_len
        zmin = float(min_coords[2]) - 0.4 * domain_scale * char_len
        zmax = float(max_coords[2]) + 0.4 * domain_scale * char_len

        ny = max(10, min(150, int(round((ymax - ymin) / base_dx))))
        nz = max(10, min(150, int(round((zmax - zmin) / base_dx))))

        if half_model:
            nz_half = max(5, nz // 2)
            bmesh_content = generate_half_box_blockmesh(
                xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, z0=zc, zmax=zmax, nx=nx, ny=ny, nz_half=nz_half
            )
            base_cells = nx * ny * nz_half
            grid_desc = f"Half Box Z>=zc ({nx}x{ny}x{nz_half})"
            loc_z = zc + 0.1 * (zmax - zc)
        else:
            bmesh_content = generate_box_blockmesh(
                xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, zmin=zmin, zmax=zmax, nx=nx, ny=ny, nz=nz
            )
            base_cells = nx * ny * nz
            grid_desc = f"Box ({nx}x{ny}x{nz})"
            loc_z = zc
        blockmesh_dict_path.write_text(bmesh_content, encoding="utf-8")
        loc_x = xmin + 0.05 * (xmax - xmin)
        loc_y = yc

    # 後流（Wake）細分化ボックス
    wake_xmin = float(min_coords[0]) - 0.2 * char_len
    wake_xmax = float(max_coords[0]) + 2.0 * char_len
    wake_ymin = float(min_coords[1]) - 0.5 * char_len
    wake_ymax = float(max_coords[1]) + 0.5 * char_len
    wake_zmin = float(min_coords[2]) - 0.5 * char_len
    wake_zmax = float(max_coords[2]) + 0.5 * char_len

    mesh_params = {
        "LOC_X": f"{loc_x:.6f}",
        "LOC_Y": f"{loc_y:.6f}",
        "LOC_Z": f"{loc_z:.6f}",
        "WAKE_XMIN": f"{wake_xmin:.6f}",
        "WAKE_XMAX": f"{wake_xmax:.6f}",
        "WAKE_YMIN": f"{wake_ymin:.6f}",
        "WAKE_YMAX": f"{wake_ymax:.6f}",
        "WAKE_ZMIN": f"{wake_zmin:.6f}",
        "WAKE_ZMAX": f"{wake_zmax:.6f}",
    }

    info = {
        "bbox_m": (float(sizes[0]), float(sizes[1]), float(sizes[2])),
        "char_len": char_len,
        "grid_cells_base": base_cells,
        "grid_desc": grid_desc,
        "triangles": len(m.vectors),
    }

    return {"params": mesh_params, "info": info}


PID_FILE = Path(__file__).resolve().parent / ".active_cfd_pid.json"

def save_active_process(pgid: int, work_dir: Path, script_name: str, mode: str = "foreground"):
    import json
    PID_FILE.write_text(
        json.dumps({"pgid": pgid, "work_dir": str(work_dir), "script": script_name, "mode": mode}),
        encoding="utf-8",
    )

def clear_active_process():
    if PID_FILE.exists():
        try:
            PID_FILE.unlink()
        except OSError:
            pass

def get_active_process() -> dict | None:
    import json
    if not PID_FILE.exists():
        return None
    try:
        data = json.loads(PID_FILE.read_text(encoding="utf-8"))
        pgid = int(data["pgid"])
        os.killpg(pgid, 0)
        return data
    except Exception:
        clear_active_process()
        return None

def stop_active_process() -> tuple[bool, str]:
    data = get_active_process()
    if not data:
        return False, "現在実行中のCFDプロセスは見つかりませんでした。"
    pgid = int(data["pgid"])
    try:
        os.killpg(pgid, signal.SIGTERM)
        time.sleep(1.0)
        try:
            os.killpg(pgid, 0)
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    except ProcessLookupError:
        pass
    finally:
        clear_active_process()
    return True, f"実行中の解析プロセス (PGID: {pgid}) を安全に停止しました。"

def run_shell_script(work_dir: Path, script_name: str, log_callback=None, detach: bool = False):
    """指定されたシェルスクリプトを実行し、時刻・経過時間付きでログをストリーミングまたはバックグラウンド起動する"""
    script_path = work_dir / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"実行スクリプトが見つかりません: {script_path}")

    if detach:
        bg_log = work_dir / "simulation/log.gui_bg"
        bg_log.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(bg_log, "w", encoding="utf-8")
        process = subprocess.Popen(
            ["bash", script_name],
            cwd=str(work_dir),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
        save_active_process(process.pid, work_dir, script_name, mode="background")
        return

    start_ts = time.time()
    current_stage = "初期化"

    process = subprocess.Popen(
        ["bash", script_name],
        cwd=str(work_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    save_active_process(process.pid, work_dir, script_name, mode="foreground")

    assert process.stdout is not None
    for line in process.stdout:
        clean_line = line.rstrip("\n")
        if clean_line.startswith("===") and clean_line.endswith("==="):
            current_stage = clean_line.strip("= ").strip()

        now_str = datetime.now().strftime("%H:%M:%S")
        elapsed = int(time.time() - start_ts)
        mins, secs = divmod(elapsed, 60)
        stamped_line = f"[{now_str} +{mins:02d}:{secs:02d}] {clean_line}"

        if log_callback:
            log_callback(stamped_line)

    ret_code = process.wait()
    if ret_code != 0:
        fail_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        elapsed = int(time.time() - start_ts)
        mins, secs = divmod(elapsed, 60)
        raise RuntimeError(
            f"発生時刻: {fail_time} (開始から {mins}分{secs:02d}秒経過) | "
            f"実行工程: [{current_stage}] | スクリプト: {script_name} (終了コード: {ret_code})"
        )



MESH_SYSTEM_FILES = {
    "blockMeshDict",
    "snappyHexMeshDict",
    "surfaceFeatureExtractDict",
    "meshQualityDict",
}


def _strip_foam_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def _parse_polymesh_boundary(boundary_path: Path) -> list[tuple[str, str]]:
    if not boundary_path.exists():
        return []
    txt = _strip_foam_comments(boundary_path.read_text(encoding="utf-8", errors="ignore"))
    m = re.search(r"(?m)^\s*\d+\s*\(", txt)
    if not m:
        return []
    i, n = m.end(), len(txt)
    patches = []
    while i < n:
        while i < n and txt[i].isspace():
            i += 1
        if i >= n or txt[i] == ")":
            break
        m_name = re.match(r'("([^"]+)"|[^\s{};()]+)\s*\{', txt[i:])
        if not m_name:
            break
        pname = m_name.group(2) if m_name.group(2) is not None else m_name.group(1)
        j = i + m_name.end()
        depth = 1
        while j < n and depth > 0:
            if txt[j] == "{":
                depth += 1
            elif txt[j] == "}":
                depth -= 1
            j += 1
        body = txt[i + m_name.end() : j - 1]
        m_type = re.search(r"\btype\s+([^\s;]+)\s*;", body)
        patches.append((pname, m_type.group(1) if m_type else ""))
        i = j
    return patches


def _find_boundary_field_span(text: str) -> tuple[int, int] | None:
    m = re.search(r"(?m)^\s*boundaryField\b\s*\{", text)
    if not m:
        return None
    i, n = m.end(), len(text)
    depth, in_block, in_line = 1, False, False
    while i < n and depth > 0:
        ch, nxt = text[i], text[i : i + 2]
        if in_block:
            if nxt == "*/":
                in_block, i = False, i + 2
                continue
        elif in_line:
            if ch == "\n":
                in_line = False
        else:
            if nxt == "/*":
                in_block, i = True, i + 2
                continue
            if nxt == "//":
                in_line, i = True, i + 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return (m.end(), i)
        i += 1
    return None


def _parse_boundary_field_entries(body: str) -> dict[str, str]:
    txt = _strip_foam_comments(body)
    i, n, entries = 0, len(txt), {}
    while i < n:
        while i < n and txt[i].isspace():
            i += 1
        if i >= n:
            break
        if txt[i] == "#":
            nl = txt.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        m = re.match(r'("([^"]+)"|[^\s{};()]+)\s*\{', txt[i:])
        if not m:
            break
        key = m.group(2) if m.group(2) is not None else m.group(1)
        j, depth = i + m.end(), 1
        while j < n and depth > 0:
            if txt[j] == "{":
                depth += 1
            elif txt[j] == "}":
                depth -= 1
            j += 1
        inner = txt[i + m.end() : j - 1]
        m_type = re.search(r"\btype\s+([^\s;]+)\s*;", inner)
        entries[key] = m_type.group(1) if m_type else ""
        i = j
    return entries


def _is_half_model_mesh(sim_dir: Path) -> bool:
    patches = _parse_polymesh_boundary(sim_dir / "constant/polyMesh/boundary")
    if patches:
        return any(pt in {"symmetryPlane", "symmetry"} for _, pt in patches)
    bmesh = sim_dir / "system/blockMeshDict"
    if bmesh.exists():
        return bool(re.search(r"\bsymPlane\b", _strip_foam_comments(bmesh.read_text(encoding="utf-8", errors="ignore"))))
    return False


def _read_stl_bounds(sim_dir: Path):
    import struct
    tri_dir = sim_dir / "constant/triSurface"
    if not tri_dir.exists():
        return None, None
    preferred = tri_dir / "target.stl"
    stls = [preferred] if preferred.exists() else sorted(tri_dir.glob("*.stl"))
    if not stls:
        return None, None
    raw = stls[0].read_bytes()
    xs, ys, zs = [], [], []
    if len(raw) >= 84 and 84 + struct.unpack("<I", raw[80:84])[0] * 50 == len(raw):
        for i in range(struct.unpack("<I", raw[80:84])[0]):
            v = struct.unpack("<12fH", raw[84 + i * 50 : 134 + i * 50])
            xs.extend((v[3], v[6], v[9]))
            ys.extend((v[4], v[7], v[10]))
            zs.extend((v[5], v[8], v[11]))
    else:
        for ln in raw.decode("utf-8", "ignore").splitlines():
            s = ln.strip()
            if s.startswith("vertex "):
                p = s.split()
                if len(p) >= 4:
                    xs.append(float(p[1]))
                    ys.append(float(p[2]))
                    zs.append(float(p[3]))
    if not xs:
        return None, None
    min_m = (min(xs), min(ys), min(zs))
    return min_m, (max(xs) - min_m[0], max(ys) - min_m[1], max(zs) - min_m[2])


def _read_freestream_u(sim_dir: Path, params: dict) -> tuple[float, float, float]:
    fsc = sim_dir / "0.org/include/freestreamConditions"
    if fsc.exists():
        txt = _strip_foam_comments(fsc.read_text(encoding="utf-8", errors="ignore"))
        m = re.search(r"\bU\s+\(\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*\)\s*;", txt)
        if m:
            return float(m.group(1)), float(m.group(2)), float(m.group(3))
    return float(params.get("UX", 100.0)), float(params.get("UY", 0.0)), float(params.get("UZ", 0.0))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def update_force_coeffs_in_casedir(
    work_dir: Path, params: dict, stl_bbox_m=None, stl_min_m=None,
    ref_mode="frontal", custom_aref=None, custom_lref=None,
    custom_cofr=None, aref_is_full=True, log_callback=None,
):
    import json, math
    sim_dir = work_dir / "simulation"
    ref_file = work_dir / ".stl_aero_ref.json"
    real_min, real_bbox = _read_stl_bounds(sim_dir)
    if real_min is not None and real_bbox is not None:
        stl_min_m, stl_bbox_m = real_min, real_bbox
        ref_file.write_text(json.dumps({"bbox_m": list(stl_bbox_m), "min_m": list(stl_min_m)}), encoding="utf-8")
    elif stl_bbox_m is not None and stl_min_m is not None:
        ref_file.write_text(json.dumps({"bbox_m": list(stl_bbox_m), "min_m": list(stl_min_m)}), encoding="utf-8")
    elif ref_file.exists():
        d = json.loads(ref_file.read_text(encoding="utf-8"))
        stl_bbox_m = tuple(d["bbox_m"])
        stl_min_m = tuple(d["min_m"]) if "min_m" in d else None
    cdict = sim_dir / "system/controlDict"
    if not cdict.exists():
        return
    txt = cdict.read_text(encoding="utf-8")
    rho_inf = float(params.get("PRESSURE", 101325.0)) / (287.058 * max(1.0, float(params.get("TEMPERATURE", 300.0))))
    ux, uy, uz = _read_freestream_u(sim_dir, params)
    mag_u = math.sqrt(ux * ux + uy * uy + uz * uz)
    drag_dir = (ux / mag_u, uy / mag_u, uz / mag_u) if mag_u >= 1e-12 else (1.0, 0.0, 0.0)
    m_pa = re.search(r"(?m)^\s*pitchAxis\s+\(\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*\)\s*;", txt)
    pa = tuple(float(m_pa.group(k)) for k in (1, 2, 3)) if m_pa else (0.0, 0.0, 1.0)
    lift_raw = _cross(pa, drag_dir) if abs(pa[2]) >= abs(pa[1]) else _cross(drag_dir, pa)
    lift_norm = math.sqrt(sum(v * v for v in lift_raw))
    lift_dir = tuple(v / lift_norm for v in lift_raw) if lift_norm > 1e-9 else (0.0, 1.0, 0.0)
    is_half = _is_half_model_mesh(sim_dir)
    l_ref = custom_lref if (custom_lref and custom_lref > 0) else (max(1e-6, stl_bbox_m[0]) if stl_bbox_m else 1.0)
    if custom_aref and custom_aref > 0:
        a_ref_full = float(custom_aref) if aref_is_full else float(custom_aref) * (2.0 if is_half else 1.0)
        a_ref = (a_ref_full * 0.5) if (is_half and aref_is_full) else float(custom_aref)
    elif stl_bbox_m:
        dx, dy, dz = stl_bbox_m
        a_ref_full = max(1e-8, dx * dz) if ref_mode == "planform" else max(1e-8, math.pi * (0.5 * max(dy, dz)) ** 2)
        a_ref = a_ref_full * 0.5 if is_half else a_ref_full
    else:
        a_ref_full, a_ref = 1.0, (0.5 if is_half else 1.0)
    if custom_cofr is not None:
        cofr = tuple(float(v) for v in custom_cofr)
    elif stl_bbox_m is not None and stl_min_m is not None:
        cz = stl_min_m[2] if (is_half and stl_min_m[2] >= -1e-6) else (stl_min_m[2] + 0.5 * stl_bbox_m[2])
        cofr = (stl_min_m[0] + 0.5 * stl_bbox_m[0], stl_min_m[1] + 0.5 * stl_bbox_m[1], cz)
    else:
        cofr = None
    for k, v in [("rhoInf", rho_inf), ("magUInf", mag_u), ("lRef", l_ref), ("Aref", a_ref)]:
        txt = re.sub(rf"(?m)^(\s*{k}\s+)[0-9.eE+-]+;", f"\\g<1>{v:.6g};", txt, count=1)
    for k, vec in [("dragDir", drag_dir), ("liftDir", lift_dir)]:
        txt = re.sub(rf"(?m)^(\s*{k}\s+)\([^)]+\);", f"\\g<1>({vec[0]:.6g} {vec[1]:.6g} {vec[2]:.6g});", txt, count=1)
    if cofr is not None:
        txt = re.sub(r"(?m)^(\s*CofR\s+)\([^)]+\);", f"\\g<1>({cofr[0]:.6g} {cofr[1]:.6g} {cofr[2]:.6g});", txt, count=1)
    cdict.write_text(txt, encoding="utf-8")
    if log_callback:
        cofr_str = f"({cofr[0]:.4g}, {cofr[1]:.4g}, {cofr[2]:.4g})" if cofr is not None else "unchanged"
        log_callback(f"[空力基準値] half={is_half} | rhoInf={rho_inf:.4f} kg/m3 | U={mag_u:.2f} m/s | lRef={l_ref:.4f} m | Aref(solver)={a_ref:.6f} m2 (full={a_ref_full:.6f}) | CofR={cofr_str} | dragDir=({drag_dir[0]:.4f},{drag_dir[1]:.4f},{drag_dir[2]:.4f})")


def inject_symplane_boundary_conditions(sim_dir: Path, force_symplane: bool = False):
    """polyMesh/boundary（またはblockMeshDict）を正本として対称面境界を 0.org / 0 へ追記する"""
    patches = _parse_polymesh_boundary(sim_dir / "constant/polyMesh/boundary")
    sym_patches = [(n, t) for n, t in patches if t in {"symmetryPlane", "symmetry"}]
    if not sym_patches and (force_symplane or _is_half_model_mesh(sim_dir)):
        sym_patches = [("symPlane", "symmetryPlane")]
    if not sym_patches:
        return
    for folder_name in ["0.org", "0"]:
        bdir = sim_dir / folder_name
        if not bdir.exists():
            continue
        for fpath in bdir.iterdir():
            if not fpath.is_file():
                continue
            txt = fpath.read_text(encoding="utf-8", errors="ignore")
            span = _find_boundary_field_span(txt)
            if span is None:
                continue
            entries = _parse_boundary_field_entries(txt[span[0] : span[1]])
            inserts = [
                f"\n    {pname}\n    {{\n        type            {ptype};\n    }}\n"
                for pname, ptype in sym_patches
                if pname not in entries
            ]
            if inserts:
                txt = txt[: span[1]] + "".join(inserts) + txt[span[1] :]
                fpath.write_text(txt, encoding="utf-8")


def validate_case_before_run(sim_dir: Path):
    """decomposePar 前にパッチ整合と dragDir/U 整合を検査する"""
    import math
    patches = [(n, t) for n, t in _parse_polymesh_boundary(sim_dir / "constant/polyMesh/boundary") if not n.startswith("processor")]
    if not patches:
        return
    errors = []
    for folder_name in ["0.org", "0"]:
        bdir = sim_dir / folder_name
        if not bdir.exists():
            continue
        for fpath in sorted(bdir.iterdir()):
            if not fpath.is_file():
                continue
            span = _find_boundary_field_span(txt := fpath.read_text(encoding="utf-8", errors="ignore"))
            if span is None:
                continue
            entries = _parse_boundary_field_entries(txt[span[0] : span[1]])
            for pname, ptype in patches:
                if pname in entries:
                    if ptype in {"symmetryPlane", "symmetry"} and entries[pname] != ptype:
                        errors.append(f"{folder_name}/{fpath.name}: {pname} type不一致 ({entries[pname]} != {ptype})")
                    continue
                matched = False
                for k in entries:
                    if any(ch in k for ch in ".*+?[]()|"):
                        try:
                            if re.fullmatch(k, pname):
                                matched = True
                                break
                        except re.error:
                            continue
                if not matched:
                    errors.append(f"{folder_name}/{fpath.name}: boundaryField に '{pname}' ({ptype}) がありません")
    cdict = sim_dir / "system/controlDict"
    if cdict.exists():
        ctxt = _strip_foam_comments(cdict.read_text(encoding="utf-8", errors="ignore"))
        m_dd = re.search(r"\bdragDir\s+\(\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s*\)\s*;", ctxt)
        ux, uy, uz = _read_freestream_u(sim_dir, {})
        mag_u = math.sqrt(ux * ux + uy * uy + uz * uz)
        if m_dd and mag_u > 1e-12:
            dd = (float(m_dd.group(1)), float(m_dd.group(2)), float(m_dd.group(3)))
            dmag = math.sqrt(sum(v * v for v in dd))
            if dmag > 1e-12 and (dd[0] * ux + dd[1] * uy + dd[2] * uz) / (dmag * mag_u) < 0.9999:
                errors.append(f"controlDict の dragDir {dd} が主流 U ({ux:.4g}, {uy:.4g}, {uz:.4g}) とズレています")
    if errors:
        raise ValueError("事前整合チェックで不整合を検出しました:\n" + "\n".join(f"- {e}" for e in errors))



def configure_shock_amr(sim_dir: Path, enable_amr: bool, max_refinement: int = 2, max_cells: int = 4500000):
    """衝撃波AMR用の constant/dynamicMeshDict と controlDict の grad(p) 関数を設定する"""
    dyn_path = sim_dir / "constant" / "dynamicMeshDict"
    cdict_path = sim_dir / "system" / "controlDict"

    if not enable_amr:
        if dyn_path.exists():
            dyn_path.unlink()
        return

    dyn_content = f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      dynamicMeshDict;
}}

dynamicFvMesh   dynamicRefineFvMesh;

dynamicRefineFvMeshCoeffs
{{
    refineInterval  20;
    field           magGradP;
    lowerRefineLevel 50000.0;
    upperRefineLevel 1e12;
    unrefineLevel   10000.0;
    nBufferLayers   2;
    maxRefinement   {max_refinement};
    maxCells        {max_cells};
    correctFluxes
    (
        phi none
    );
    dumpLevel       true;
}}
"""
    dyn_path.write_text(dyn_content, encoding="utf-8")

    # controlDict に magGradP (圧力勾配の大きさ) を計算する functionObject を追記
    if cdict_path.exists():
        ctxt = cdict_path.read_text(encoding="utf-8")
        if "magGradP" not in ctxt and "functions" in ctxt:
            grad_fn = """functions
{
    gradP_AMR
    {
        type            grad;
        libs            ("libfieldFunctionObjects.so");
        field           p;
        result          gradP;
        executeControl  timeStep;
        executeInterval 1;
        writeControl    none;
    }
    magGradP_AMR
    {
        type            mag;
        libs            ("libfieldFunctionObjects.so");
        field           gradP;
        result          magGradP;
        executeControl  timeStep;
        executeInterval 1;
        writeControl    none;
    }"""
            ctxt = ctxt.replace("functions\n{", grad_fn, 1).replace("functions{", grad_fn, 1)
            cdict_path.write_text(ctxt, encoding="utf-8")

def execute_workflow(
    template_dir: str,
    work_dir: str,
    params: dict[str, str],
    log_callback=None,
    script_name: str = "./runSim",
    reuse_existing_dir: bool = False,
    stl_config: dict | None = None,
    detach: bool = False,
    aero_ref_config: dict | None = None,
    require_new_dir: bool = False,
):
    """テンプレート複製・プレースホルダ置換・OpenFOAMスクリプト実行を統合管理する"""
    src = Path(template_dir).resolve()
    dst = Path(work_dir).resolve()
    _draft_names = {"case_config.json", ".case_config.json.tmp", "source_stl"}
    _non_draft = [e for e in dst.iterdir() if e.name not in _draft_names] if dst.exists() else []
    if require_new_dir and _non_draft:
        raise FileExistsError(
            f"出力フォルダ '{dst.name}' は既に存在します。過去データの誤参照を防ぐため、新しいケースフォルダ名を指定してください。"
        )

    if not reuse_existing_dir:
        if dst.exists() and not _non_draft:
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
    else:
        src_sys, dst_sys = src / "simulation/system", dst / "simulation/system"
        if src_sys.exists():
            dst_sys.mkdir(parents=True, exist_ok=True)
            for item in src_sys.iterdir():
                if item.name in MESH_SYSTEM_FILES and (dst_sys / item.name).exists():
                    continue
                target = dst_sys / item.name
                if item.is_dir():
                    if target.exists(): shutil.rmtree(target)
                    shutil.copytree(item, target)
                else:
                    shutil.copy2(item, target)
        src_0org, dst_0org = src / "simulation/0.org", dst / "simulation/0.org"
        if src_0org.exists():
            if dst_0org.exists(): shutil.rmtree(dst_0org)
            shutil.copytree(src_0org, dst_0org)

    merged_params = dict(params)
    stl_summary = None

    if stl_config is not None:
        dest_stl = dst / "simulation/constant/triSurface/target.stl"
        bmesh_path = dst / "simulation/system/blockMeshDict"
        res = analyze_and_prepare_stl(
            stl_bytes=stl_config["stl_bytes"],
            dest_stl_path=dest_stl,
            blockmesh_dict_path=bmesh_path,
            is_mm=stl_config["is_mm"],
            domain_shape=stl_config.get("domain_shape", "box"),
            domain_scale=stl_config["domain_scale"],
            base_dx=stl_config["base_dx"],
            stl_rotation=stl_config.get("stl_rotation", "none"),
            half_model=bool(stl_config.get("half_model", False)),
            roll_deg=float(stl_config.get("roll_deg", 0.0)),
        )
        if stl_config.get("half_model", False):
            inject_symplane_boundary_conditions(dst / "simulation")
        merged_params.update(res["params"])
        stl_summary = res["info"]
        if log_callback and stl_summary:
            bx, by, bz = stl_summary["bbox_m"]
            log_callback(
                f"[STL自動解析] 寸法: {bx:.4f} x {by:.4f} x {bz:.4f} m | "
                f"背景格子: {stl_summary['grid_desc']} ({stl_summary['grid_cells_base']:,} cells)"
            )

    replace_placeholders_in_dir(dst, merged_params)
    if "END_TIME" in merged_params:
        cdict = dst / "simulation/system/controlDict"
        if cdict.exists():
            ctxt = cdict.read_text(encoding="utf-8")
            ctxt = re.sub(r"(endTime\s+)[0-9.eE+-]+;", f"\\g<1>{merged_params['END_TIME']};", ctxt)
            cdict.write_text(ctxt, encoding="utf-8")
    rc = aero_ref_config or {}
    inject_symplane_boundary_conditions(dst / "simulation", force_symplane=bool(stl_config and stl_config.get("half_model", False)))
    update_force_coeffs_in_casedir(
        dst, merged_params,
        stl_summary.get("bbox_m") if stl_summary else None,
        stl_summary.get("min_m") if stl_summary else None,
        ref_mode=rc.get("ref_mode", "frontal"),
        custom_aref=rc.get("custom_aref"),
        custom_lref=rc.get("custom_lref"),
        custom_cofr=rc.get("custom_cofr"),
        aref_is_full=rc.get("aref_is_full", True),
        log_callback=log_callback,
    )
    if "sim" in script_name.lower():
        validate_case_before_run(dst / "simulation")
    try:
        run_shell_script(dst, script_name=script_name, log_callback=log_callback, detach=detach)
    finally:
        if not detach:
            clear_active_process()
    return stl_summary


def extract_total_cells(sim_dir: Path) -> int | None:
    """log.checkMesh から総セル数を抽出する"""
    check_log = sim_dir / "log.checkMesh"
    if not check_log.exists():
        return None
    text = check_log.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"cells:\s+(\d+)", text)
    return int(m.group(1)) if m else None
