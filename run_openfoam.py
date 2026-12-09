from datetime import datetime
import time
import math
import re
import shutil
import subprocess
from pathlib import Path
import numpy as np
from stl import mesh as stl_mesh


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


def analyze_and_prepare_stl(
    stl_bytes: bytes,
    dest_stl_path: Path,
    blockmesh_dict_path: Path,
    is_mm: bool,
    domain_shape: str,
    domain_scale: float,
    base_dx: float,
    stl_rotation: str = "none",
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

    if domain_shape == "ogrid":
        # 円柱 (O-grid) 領域の計算
        obj_r = 0.5 * math.hypot(float(sizes[1]), float(sizes[2]))
        r_max = max(obj_r * 3.0, 0.4 * domain_scale * char_len)
        c = 0.35 * r_max
        nt = max(8, min(60, int(round((2.0 * c) / base_dx))))
        nr = max(8, min(60, int(round((r_max - c) / base_dx))))

        bmesh_content = generate_ogrid_blockmesh(
            xmin=xmin, xmax=xmax, yc=yc, zc=zc, r_max=r_max, nx=nx, nt=nt, nr=nr
        )
        blockmesh_dict_path.write_text(bmesh_content, encoding="utf-8")

        base_cells = nx * (nt * nt + 4 * nt * nr)
        grid_desc = f"O-grid (nx={nx}, nt={nt}, nr={nr}, R={r_max:.3f}m)"
        loc_x = xmin + 0.05 * (xmax - xmin)
        loc_y = yc
        loc_z = zc
    else:
        # 直方体 (Box) 領域の計算
        ymin = float(min_coords[1]) - 0.4 * domain_scale * char_len
        ymax = float(max_coords[1]) + 0.4 * domain_scale * char_len
        zmin = float(min_coords[2]) - 0.4 * domain_scale * char_len
        zmax = float(max_coords[2]) + 0.4 * domain_scale * char_len

        ny = max(10, min(150, int(round((ymax - ymin) / base_dx))))
        nz = max(10, min(150, int(round((zmax - zmin) / base_dx))))

        bmesh_content = generate_box_blockmesh(
            xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax, zmin=zmin, zmax=zmax, nx=nx, ny=ny, nz=nz
        )
        blockmesh_dict_path.write_text(bmesh_content, encoding="utf-8")

        base_cells = nx * ny * nz
        grid_desc = f"Box ({nx}x{ny}x{nz})"
        loc_x = xmin + 0.05 * (xmax - xmin)
        loc_y = yc
        loc_z = zc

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


def run_shell_script(work_dir: Path, script_name: str, log_callback=None):
    """指定されたシェルスクリプトを実行し、時刻・経過時間付きでログをストリーミングする"""
    script_path = work_dir / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"実行スクリプトが見つかりません: {script_path}")

    start_ts = time.time()
    current_stage = "初期化"

    process = subprocess.Popen(
        ["bash", script_name],
        cwd=str(work_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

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


def execute_workflow(
    template_dir: str,
    work_dir: str,
    params: dict[str, str],
    log_callback=None,
    script_name: str = "./runSim",
    reuse_existing_dir: bool = False,
    stl_config: dict | None = None,
):
    """テンプレート複製・プレースホルダ置換・OpenFOAMスクリプト実行を統合管理する"""
    src = Path(template_dir).resolve()
    dst = Path(work_dir).resolve()

    if not reuse_existing_dir:
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        for sub in ["system", "0.org"]:
            src_sub = src / "simulation" / sub
            dst_sub = dst / "simulation" / sub
            if src_sub.exists():
                if dst_sub.exists():
                    shutil.rmtree(dst_sub)
                shutil.copytree(src_sub, dst_sub)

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
        )
        merged_params.update(res["params"])
        stl_summary = res["info"]
        if log_callback and stl_summary:
            bx, by, bz = stl_summary["bbox_m"]
            log_callback(
                f"[STL自動解析] 寸法: {bx:.4f} x {by:.4f} x {bz:.4f} m | "
                f"背景格子: {stl_summary['grid_desc']} ({stl_summary['grid_cells_base']:,} cells)"
            )

    replace_placeholders_in_dir(dst, merged_params)
    run_shell_script(dst, script_name=script_name, log_callback=log_callback)
    return stl_summary


def extract_total_cells(sim_dir: Path) -> int | None:
    """log.checkMesh から総セル数を抽出する"""
    check_log = sim_dir / "log.checkMesh"
    if not check_log.exists():
        return None
    text = check_log.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"cells:\s+(\d+)", text)
    return int(m.group(1)) if m else None
