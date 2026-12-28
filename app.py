import resource_guard
from run_openfoam import get_active_process, stop_active_process
import io
import math
import os
import re
from datetime import datetime, timedelta
import subprocess
import time
import psutil
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from stl import mesh as stl_mesh
from run_openfoam import execute_workflow, extract_total_cells
import case_config


def get_next_available_case_name(base_prefix: str) -> str:
    idx = 1
    while True:
        cand = f"{base_prefix}_{idx:02d}"
        if not Path(f"./{cand}").exists():
            return cand
        idx += 1

st.set_page_config(page_title="HiSA 空力解析 GUI (2D / 3D STL)", layout="wide")

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 1rem;
            max-width: 96%;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("HiSA 圧縮性流体解析 GUI")


def format_eta_tag(start_ts: float, progress_ratio: float) -> str:
    """開始時刻(epoch)と進捗率(0.0~1.0)から残り時間と終了予定時刻文字列を返す"""
    if progress_ratio <= 0.01 or progress_ratio >= 1.0:
        return ""
    elapsed = time.time() - start_ts
    if elapsed < 2.0:
        return ""
    rem_sec = max(0, int(elapsed * (1.0 - progress_ratio) / progress_ratio))
    eta_dt = datetime.now() + timedelta(seconds=rem_sec)
    mins, secs = divmod(rem_sec, 60)
    hours, mins = divmod(mins, 60)
    rem_str = f"{hours}時間{mins:02d}分" if hours > 0 else f"{mins}分{secs:02d}秒"
    return f" | 残り約 {rem_str} (終了予定 {eta_dt.strftime('%H:%M')})"


def get_memory_status() -> tuple[float, float, float]:
    """(使用量GB, 総容量GB, 使用率%) を返す"""
    mem = psutil.virtual_memory()
    used_gb = mem.used / (1024 ** 3)
    total_gb = mem.total / (1024 ** 3)
    return used_gb, total_gb, mem.percent


def parse_hisa_residuals(log_lines: list[str]) -> pd.DataFrame:
    records = []
    current_time = None
    current_res = {}
    time_pattern = re.compile(r"^(?:\[[^\]]+\]\s*)?Time\s*=\s*([0-9.eE+-]+)")
    res_pattern = re.compile(
        r"Solving for\s+([a-zA-Z0-9_]+),\s+Initial residual\s*=\s*([0-9.eE+-]+)"
    )

    for line in log_lines:
        t_match = time_pattern.match(line.strip())
        if t_match:
            if current_time is not None and current_res:
                records.append({"Time": current_time, **current_res})
            current_time = float(t_match.group(1))
            current_res = {}
            continue

        r_match = res_pattern.search(line)
        if r_match and current_time is not None:
            current_res[r_match.group(1)] = max(float(r_match.group(2)), 1e-16)

    if current_time is not None and current_res:
        records.append({"Time": current_time, **current_res})

    return pd.DataFrame(records).set_index("Time") if records else pd.DataFrame()


def load_latest_force_coeffs(sim_dir: Path) -> pd.DataFrame | None:
    post_dir = sim_dir / "postProcessing"
    if not post_dir.exists():
        return None
    def _coeff_sort_key(fp: Path):
        # OpenFOAM の postProcessing/<func>/<time>/coefficient.dat を時刻の数値順で並べる
        try:
            return (1, float(fp.parent.name), fp.as_posix())
        except ValueError:
            return (0, 0.0, fp.as_posix())

    coeff_files = sorted(post_dir.rglob("coefficient.dat"), key=_coeff_sort_key)
    if not coeff_files:
        return None
    lines = coeff_files[-1].read_text(encoding="utf-8", errors="ignore").splitlines()
    header = None
    rows = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            if "Time" in s and "Cd" in s:
                header = s.lstrip("#").strip().split()
            continue
        try:
            rows.append([float(x) for x in s.split()])
        except ValueError:
            continue
    if not rows:
        return None
    if header and len(header) == len(rows[0]):
        return pd.DataFrame(rows, columns=header).set_index("Time")
    return pd.DataFrame(rows).set_index(0)


def build_domain_stl_preview(
    stl_bytes: bytes,
    is_mm: bool,
    stl_rotation: str,
    domain_shape: str,
    domain_scale: float,
    base_dx: float,
    show_full_domain: bool = True,
    roll_deg: float = 0.0,
    show_symmetry_plane: bool = False,
):
    """メッシュ生成前にSTLと計算領域(Box/O-grid)の位置・向き関係を3D可視化する"""
    m = stl_mesh.Mesh.from_file("preview.stl", fh=io.BytesIO(stl_bytes))
    if is_mm:
        m.vectors *= 0.001
    if stl_rotation == "pos_x_to_neg_x":
        m.rotate([0.0, 1.0, 0.0], math.radians(180.0))
    elif stl_rotation == "pos_z_to_neg_x":
        m.rotate([0.0, 1.0, 0.0], math.radians(-90.0))
    elif stl_rotation == "neg_z_to_neg_x":
        m.rotate([0.0, 1.0, 0.0], math.radians(90.0))
    elif stl_rotation == "pos_y_to_neg_x":
        m.rotate([0.0, 0.0, 1.0], math.radians(90.0))
    elif stl_rotation == "neg_y_to_neg_x":
        m.rotate([0.0, 0.0, 1.0], math.radians(-90.0))
    if abs(roll_deg) > 1e-6:
        m.rotate([1.0, 0.0, 0.0], math.radians(roll_deg))

    min_c = m.min_
    max_c = m.max_
    sizes = max_c - min_c
    char_len = max(float(sizes.max()), 1e-4)

    xmin = float(min_c[0]) - 0.4 * domain_scale * char_len
    xmax = float(max_c[0]) + 0.6 * domain_scale * char_len
    yc = 0.5 * float(min_c[1] + max_c[1])
    zc = 0.5 * float(min_c[2] + max_c[2])
    nx = max(10, min(160, int(round((xmax - xmin) / base_dx))))

    fig = go.Figure()

    # 軽量化のため、三角形が多すぎる場合は間引いて高速表示
    vectors = m.vectors
    max_tris = 12000
    if len(vectors) > max_tris:
        step = math.ceil(len(vectors) / max_tris)
        vectors = vectors[::step]

    pts = vectors.reshape(-1, 3)
    n_tri = len(vectors)
    i_idx = np.arange(0, 3 * n_tri, 3)
    j_idx = i_idx + 1
    k_idx = i_idx + 2

    fig.add_trace(
        go.Mesh3d(
            x=pts[:, 0],
            y=pts[:, 1],
            z=pts[:, 2],
            i=i_idx,
            j=j_idx,
            k=k_idx,
            color="#3b82f6",
            opacity=0.95,
            name="対象STL",
            flatshading=True,
        )
    )

    # 気流流入方向（+X方向）の基準矢印
    arrow_x0 = float(min_c[0]) - 0.45 * char_len
    arrow_x1 = float(min_c[0]) - 0.08 * char_len
    fig.add_trace(
        go.Scatter3d(
            x=[arrow_x0, arrow_x1],
            y=[yc, yc],
            z=[zc, zc],
            mode="lines+markers+text",
            line=dict(color="#ef4444", width=6),
            marker=dict(size=[3, 8], color="#ef4444"),
            text=["", "主流 (+X)"],
            textposition="top center",
            name="主流方向 (+X)",
        )
    )

    if show_full_domain:
        if domain_shape == "ogrid":
            obj_r = 0.5 * math.hypot(float(sizes[1]), float(sizes[2]))
            r_max = max(obj_r * 3.0, 0.4 * domain_scale * char_len)
            c = 0.35 * r_max
            nt = max(8, min(60, int(round((2.0 * c) / base_dx))))
            nr = max(8, min(60, int(round((r_max - c) / base_dx))))
            est_cells = nx * (nt * nt + 4 * nt * nr)
            grid_info = f"O-grid 初期格子数: 約 {est_cells:,} cells (外周半径 R = {r_max:.3f} m)"

            theta = np.linspace(0, 2 * np.pi, 65)
            cy = yc + r_max * np.cos(theta)
            cz = zc + r_max * np.sin(theta)

            # 入口円・出口円・母線4本
            fig.add_trace(go.Scatter3d(x=np.full_like(theta, xmin), y=cy, z=cz, mode="lines", line=dict(color="#10b981", width=3), name="O-grid 外周"))
            fig.add_trace(go.Scatter3d(x=np.full_like(theta, xmax), y=cy, z=cz, mode="lines", line=dict(color="#10b981", width=3), showlegend=False))
            for ang in [0, np.pi / 2, np.pi, 3 * np.pi / 2]:
                py, pz = yc + r_max * math.cos(ang), zc + r_max * math.sin(ang)
                fig.add_trace(go.Scatter3d(x=[xmin, xmax], y=[py, py], z=[pz, pz], mode="lines", line=dict(color="#10b981", width=2, dash="dash"), showlegend=False))

            # 中央コア正方形枠
            sq_y = [yc - c, yc + c, yc + c, yc - c, yc - c]
            sq_z = [zc - c, zc - c, zc + c, zc + c, zc - c]
            fig.add_trace(go.Scatter3d(x=[xmin] * 5, y=sq_y, z=sq_z, mode="lines", line=dict(color="#f59e0b", width=2), name="O-grid 中央コア"))
            fig.add_trace(go.Scatter3d(x=[xmax] * 5, y=sq_y, z=sq_z, mode="lines", line=dict(color="#f59e0b", width=2), showlegend=False))
        else:
            ymin = float(min_c[1]) - 0.4 * domain_scale * char_len
            ymax = float(max_c[1]) + 0.4 * domain_scale * char_len
            zmin = float(min_c[2]) - 0.4 * domain_scale * char_len
            zmax = float(max_c[2]) + 0.4 * domain_scale * char_len
            ny = max(10, min(150, int(round((ymax - ymin) / base_dx))))
            nz = max(10, min(150, int(round((zmax - zmin) / base_dx))))
            est_cells = nx * ny * nz
            grid_info = f"Box 初期格子数: 約 {est_cells:,} cells ({nx} x {ny} x {nz})"

            bx = [xmin, xmax, xmax, xmin, xmin, None, xmin, xmax, xmax, xmin, xmin, None, xmin, xmin, None, xmax, xmax, None, xmax, xmax, None, xmin, xmin]
            by = [ymin, ymin, ymax, ymax, ymin, None, ymin, ymin, ymax, ymax, ymin, None, ymin, ymin, None, ymin, ymin, None, ymax, ymax, None, ymax, ymax]
            bz = [zmin, zmin, zmin, zmin, zmin, None, zmax, zmax, zmax, zmax, zmax, None, zmin, zmax, None, zmin, zmax, None, zmin, zmax, None, zmin, zmax]
            fig.add_trace(go.Scatter3d(x=bx, y=by, z=bz, mode="lines", line=dict(color="#10b981", width=3), name="Box 計算領域"))
    else:
        grid_info = "STL単体拡大表示中"

    if show_symmetry_plane:
        _pad = float(np.max(sizes)) * 0.35
        _x0, _x1 = float(min_c[0]) - _pad, float(max_c[0]) + _pad
        _y0, _y1 = float(min_c[1]) - _pad, float(max_c[1]) + _pad
        fig.add_trace(
            go.Mesh3d(
                x=[_x0, _x1, _x1, _x0],
                y=[_y0, _y0, _y1, _y1],
                z=[0.0, 0.0, 0.0, 0.0],
                i=[0, 0],
                j=[1, 2],
                k=[2, 3],
                color="#ef4444",
                opacity=0.28,
                name="Z=0 対称面",
                showscale=False,
                hoverinfo="name",
            )
        )

    fig.update_layout(
        scene=dict(
            aspectmode="data",
            xaxis_title="X (主流・機軸) [m]",
            yaxis_title="Y [m]",
            zaxis_title="Z [m]",
        ),
        margin=dict(l=0, r=0, t=10, b=0),
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )

    dims = (float(sizes[0]), float(sizes[1]), float(sizes[2]))
    return fig, dims, grid_info


# ==========================================
# 左サイドバー：解析モード切替 & 実行コントロール
# ==========================================
# --- ケースごとの設定保存・復元ヘルパー (case_config.py) ---
_max_cpus_init = os.cpu_count() or 8
_default_cpus_init = min(4, max(1, _max_cpus_init // 2))

_CFG_SPEC = [
    ("cfg_analysis_mode", "2D NACA翼型 (テンプレート)", "choice", [
        "2D NACA翼型 (テンプレート)",
        "3D STL自動メッシュ",
        "3D チュートリアル (ONERA M6)",
    ]),
    ("cfg_aero_ref_label", "自動: 最大断面積 π(D/2)² (ロケット標準)", "choice", [
        "自動: 最大断面積 π(D/2)² (ロケット標準)",
        "自動: 平面投影面積 ΔX × ΔZ (翼用)",
        "手動入力する",
    ]),
    ("cfg_custom_aref", 0.01, "float", (1e-6, None)),
    ("cfg_custom_lref", 1.0, "float", (1e-4, None)),
    ("cfg_aref_is_full", True, "bool", None),
    ("cfg_use_cofr", False, "bool", None),
    ("cfg_cofr_x", 0.0, "float", (None, None)),
    ("cfg_cofr_y", 0.0, "float", (None, None)),
    ("cfg_cofr_z", 0.0, "float", (None, None)),
    ("cfg_stl_unit", "m (メートル)", "choice", ["m (メートル)", "mm (ミリメートル)"]),
    ("cfg_stl_rot_label", "そのまま (すでにノーズが -X 向き)", "choice", [
        "そのまま (すでにノーズが -X 向き)",
        "ノーズが +X 向き (前後反転 180°)",
        "ノーズが +Z 向き (ZアップCADで上向き作成)",
        "ノーズが -Z 向き (ZアップCADで下向き作成)",
        "ノーズが +Y 向き (YアップCADで上向き作成)",
        "ノーズが -Y 向き (YアップCADで下向き作成)",
    ]),
    ("cfg_domain_shape_label", "直方体 (Box)", "choice", ["直方体 (Box)", "円柱 (O-grid / 5ブロック)"]),
    ("cfg_half_model", True, "bool", None),
    ("stl_roll_deg", 0.0, "float", (-180.0, 180.0)),
    ("show_sym_plane", True, "bool", None),
    ("cfg_domain_scale", 15, "int", (5, 30)),
    ("cfg_base_cell_size", 0.100, "float", (0.001, None)),
    ("cfg_surf_min_level", 2, "int", (1, 6)),
    ("cfg_surf_max_level", 4, "int", (1, 7)),
    ("cfg_n_layers", 3, "int", (0, 20)),
    ("cfg_expansion_ratio", 1.20, "float", (1.05, 1.50)),
    ("cfg_wake_level", 2, "int", (0, 5)),
    ("cfg_use_polyhedral", False, "bool", None),
    ("cfg_enable_amr", False, "bool", None),
    ("cfg_mach", 1.8, "float", (0.1, 10.0)),
    ("cfg_aoa_deg", 5.0, "float", (-30.0, 30.0)),
    ("cfg_pressure", 100000.0, "float", (100.0, None)),
    ("cfg_temperature", 300.0, "float", (50.0, None)),
    ("cfg_end_time", 500, "int", (10, 100000)),
    ("cfg_n_procs", _default_cpus_init, "int", (1, _max_cpus_init)),
]


def _coerce_cfg_value(val, default, kind: str, rule):
    if kind == "choice":
        return val if val in rule else default
    if kind == "bool":
        return bool(val) if isinstance(val, (bool, int)) else default
    if kind in ("int", "float"):
        try:
            num = float(val)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(num):
            return default
        lo, hi = rule
        if lo is not None and num < lo:
            num = lo
        if hi is not None and num > hi:
            num = hi
        return int(round(num)) if kind == "int" else float(num)
    return default


def _list_existing_cases() -> list[str]:
    names = []
    for d in Path(".").iterdir():
        if not d.is_dir() or d.name.startswith("."):
            continue
        if (d / "case_config.json").exists() or (d / "simulation").exists() or (d / "mesh").exists():
            names.append(d.name)
    return sorted(names)


# ウィジェット描画「前」にケース切替・自動連番・設定復元を反映する
if "_pending_load_case" in st.session_state:
    _target = st.session_state.pop("_pending_load_case")
    _target_dir = Path(f"./{_target}")
    st.session_state["cfg_case_name"] = _target
    _new_shadow = {}
    _loaded_json = case_config.load_case_config(_target_dir)
    if _loaded_json is not None:
        _widgets = _loaded_json.get("widgets", {})
        if not isinstance(_widgets, dict):
            _widgets = {}
        for _k, _def, _kind, _rule in _CFG_SPEC:
            _v = _coerce_cfg_value(_widgets.get(_k, _def), _def, _kind, _rule)
            _new_shadow[_k] = _v
            st.session_state[_k] = _v
        _saved_stl = case_config.load_source_stl(_target_dir)
        st.session_state["_loaded_stl_case"] = _target
        st.session_state["_loaded_stl_bytes"] = _saved_stl
        st.session_state["_loaded_stl_name"] = _loaded_json.get("stl_filename") or "original.stl"
        _saved_at = _loaded_json.get("saved_at", "不明")
        _stl_note = " / 元STL復元あり" if _saved_stl is not None else " / 元STL未保存"
        st.session_state["_cfg_notice"] = ("success", f"`{_target}` の設定を読み込みました（保存: {_saved_at}{_stl_note}）")
    else:
        for _k, _def, _kind, _rule in _CFG_SPEC:
            _new_shadow[_k] = _def
            st.session_state[_k] = _def
        st.session_state["_loaded_stl_case"] = _target
        st.session_state["_loaded_stl_bytes"] = case_config.load_source_stl(_target_dir)
        st.session_state["_loaded_stl_name"] = "original.stl"
        _fb = case_config.infer_fallback_from_controldict(_target_dir)
        if _fb:
            _notes = []
            if "end_time" in _fb:
                _v = _coerce_cfg_value(_fb["end_time"], 500, "int", (10, 100000))
                _new_shadow["cfg_end_time"] = _v
                st.session_state["cfg_end_time"] = _v
                _notes.append(f"endTime={_v}")
            if "lref" in _fb:
                _v = _coerce_cfg_value(_fb["lref"], 1.0, "float", (1e-4, None))
                _new_shadow["cfg_custom_lref"] = _v
                st.session_state["cfg_custom_lref"] = _v
                _notes.append(f"lRef={_v}")
            if "aref_raw" in _fb:
                _v = _coerce_cfg_value(_fb["aref_raw"], 0.01, "float", (1e-6, None))
                _new_shadow["cfg_aero_ref_label"] = "手動入力する"
                _new_shadow["cfg_custom_aref"] = _v
                _new_shadow["cfg_aref_is_full"] = False
                st.session_state["cfg_aero_ref_label"] = "手動入力する"
                st.session_state["cfg_custom_aref"] = _v
                st.session_state["cfg_aref_is_full"] = False
                _notes.append(f"Aref={_v}（補正後値として1/2補正OFF）")
            if "cofr" in _fb and len(_fb["cofr"]) == 3:
                _new_shadow["cfg_use_cofr"] = True
                st.session_state["cfg_use_cofr"] = True
                for _ck, _cv in zip(("cfg_cofr_x", "cfg_cofr_y", "cfg_cofr_z"), _fb["cofr"]):
                    _v = _coerce_cfg_value(_cv, 0.0, "float", (None, None))
                    _new_shadow[_ck] = _v
                    st.session_state[_ck] = _v
                _notes.append("CofR=" + str(tuple(_fb["cofr"])))
            if "write_interval" in _fb:
                _notes.append(f"参考: writeInterval={_fb['write_interval']}")
            if "purge_write" in _fb:
                _notes.append(f"参考: purgeWrite={_fb['purge_write']}")
            st.session_state["_cfg_notice"] = (
                "info",
                f"`{_target}` には case_config.json が無いため controlDict から一部を補完しました（"
                + " / ".join(_notes)
                + "）。気流条件やSTL回転角は初期値のままなので必要に応じて修正し保存してください。",
            )
        else:
            st.session_state["_cfg_notice"] = (
                "warning",
                f"`{_target}` には case_config.json も controlDict も見つかりませんでした。",
            )
    st.session_state["_cfg_shadow"] = _new_shadow

if "auto_case_name" in st.session_state:
    st.session_state["cfg_case_name"] = st.session_state.pop("auto_case_name")

_shadow = st.session_state.setdefault("_cfg_shadow", {})
for _k, _def, _kind, _rule in _CFG_SPEC:
    if _k in st.session_state:
        _shadow[_k] = _coerce_cfg_value(st.session_state[_k], _def, _kind, _rule)
    else:
        _shadow.setdefault(_k, _def)
        st.session_state[_k] = _shadow[_k]

if "cfg_case_name" not in st.session_state:
    st.session_state["cfg_case_name"] = "run_case_gui_01"

_do_save_cfg = False

with st.sidebar:
    st.header("1. 解析モード選択")
    analysis_mode = st.radio(
        "解析対象",
        ["2D NACA翼型 (テンプレート)", "3D STL自動メッシュ", "3D チュートリアル (ONERA M6)"],
        key="cfg_analysis_mode",
    )
    is_3d_stl = analysis_mode == "3D STL自動メッシュ"
    is_onera = analysis_mode == "3D チュートリアル (ONERA M6)"

    st.divider()
    st.header("2. ケース管理")
    aero_ref_cfg = None
    if is_3d_stl:
        aero_ref_label = st.selectbox(
            '基準面積 Aref の算出方式',
            ['自動: 最大断面積 π(D/2)² (ロケット標準)', '自動: 平面投影面積 ΔX × ΔZ (翼用)', '手動入力する'],
            key="cfg_aero_ref_label",
        )
        if aero_ref_label == '手動入力する':
            c1, c2 = st.columns(2)
            custom_aref = c1.number_input('基準面積 Aref [m²]', min_value=1e-6, format='%.6f', key="cfg_custom_aref")
            custom_lref = c2.number_input('基準長 lRef [m]', min_value=1e-4, format='%.4f', key="cfg_custom_lref")
            aref_is_full = st.checkbox('入力した Aref はフルモデル値（半周メッシュ時は 1/2 補正）', key="cfg_aref_is_full")
            aero_ref_cfg = {'ref_mode': 'manual', 'custom_aref': custom_aref, 'custom_lref': custom_lref, 'aref_is_full': aref_is_full}
        else:
            aero_ref_cfg = {'ref_mode': 'planform' if '平面投影面積' in aero_ref_label else 'frontal', 'custom_aref': None, 'custom_lref': None, 'aref_is_full': True}
        if st.checkbox('モーメント基準点 CofR を手動指定する', key="cfg_use_cofr"):
            cx, cy, cz = st.columns(3)
            aero_ref_cfg['custom_cofr'] = (
                cx.number_input('CofR X [m]', format='%.4f', key="cfg_cofr_x"),
                cy.number_input('CofR Y [m]', format='%.4f', key="cfg_cofr_y"),
                cz.number_input('CofR Z [m]', format='%.4f', key="cfg_cofr_z"),
            )
        default_case = "run_case_stl_01"
    elif is_onera:
        default_case = "run_case_onera_01"
    else:
        default_case = "run_case_gui_01"
    _existing_cases = _list_existing_cases()
    if _existing_cases:
        _lc1, _lc2 = st.columns([3, 1])
        _cur_cn = st.session_state.get("cfg_case_name", "")
        _pick_idx = _existing_cases.index(_cur_cn) if _cur_cn in _existing_cases else 0
        _selected_existing = _lc1.selectbox(
            "既存ケースから読込",
            _existing_cases,
            index=_pick_idx,
            label_visibility="collapsed",
        )
        if _lc2.button("読込", use_container_width=True, key="btn_load_case"):
            st.session_state["_pending_load_case"] = _selected_existing
            st.rerun()
    case_name = st.text_input("出力フォルダ名", key="cfg_case_name")
    prefix_guess = "run_case_onera" if is_onera else ("run_case_stl" if is_3d_stl else "run_case")
    if st.button("➕ 未使用の連番フォルダ名を自動セット", use_container_width=True):
        st.session_state["auto_case_name"] = get_next_available_case_name(prefix_guess)
        st.rerun()
    if st.button("💾 現在の設定をこのケースに保存", use_container_width=True, key="btn_save_case_cfg"):
        _do_save_cfg = True
    sidebar_cfg_notice_area = st.empty()
    if "_cfg_notice" in st.session_state:
        _lv, _msg = st.session_state.pop("_cfg_notice")
        getattr(sidebar_cfg_notice_area, _lv)(_msg)
    _case_path = Path(f"./{case_name}")
    _draft_only_names = {"case_config.json", ".case_config.json.tmp", "source_stl"}
    case_dir_exists = _case_path.exists() and any(
        _e.name not in _draft_only_names for _e in _case_path.iterdir()
    )
    if case_dir_exists:
        st.warning(f"⚠️ `{case_name}` には既存データがあります。新規メッシュ生成・新規解析を行う場合は、新しいフォルダ名を作成してください（既存の Step 2 再計算のみ実行可能です）。")
    sim_dir = Path(f"./{case_name}/simulation")

    st.divider()
    st.header("3. 実行操作")

    mesh_btn = False
    run_btn = False

    if is_3d_stl or is_onera:
        mesh_btn = st.button("Step 1: メッシュのみ生成", use_container_width=True, disabled=case_dir_exists)
        mesh_check_dir = (Path(f"./{case_name}/mesh") if is_onera else sim_dir)
        has_mesh = (mesh_check_dir / "constant/polyMesh/points").exists()
        if has_mesh:
            total_cells = extract_total_cells(mesh_check_dir)
            cell_txt = f" ({total_cells:,} セル)" if total_cells else ""
            st.success(f"メッシュ生成済み{cell_txt}")
        run_btn = st.button(
            "Step 2: 流体解析 (HiSA) を実行",
            type="primary",
            disabled=not has_mesh,
            use_container_width=True,
        )
        bg_run_btn = st.button(
            "🚀 バックグラウンド実行 (GUIを閉じてOK)",
            disabled=not has_mesh,
            use_container_width=True,
            help="ブラウザやStreamlitを終了しても計算が継続します。メモリ節約時に最適です。",
        )
        if not has_mesh:
            st.caption("※先に Step 1 でメッシュを生成してください。")
    else:
        run_btn = st.button("解析を実行する (メッシュ+HiSA)", type="primary", use_container_width=True)
        bg_run_btn = st.button(
            "🚀 バックグラウンド実行 (GUIを閉じてOK)",
            use_container_width=True,
            help="ブラウザやStreamlitを終了しても計算が継続します。",
        )

    active_proc = get_active_process()
    if active_proc is not None:
        st.warning(f"バックグラウンド実行中 (PGID: {active_proc['pgid']})")
        if st.button("⏹️ 実行中の解析を中断する", type="secondary", use_container_width=True):
            ok, msg = stop_active_process()
            if ok:
                st.success(msg)
            else:
                st.info(msg)
            st.rerun()

    sidebar_progress_area = st.empty()

    st.divider()
    st.subheader("システムリソース (WSL2)")
    used_gb, total_gb, mem_pct = get_memory_status()
    st.progress(min(1.0, mem_pct / 100.0), text=f"メモリ使用率: {mem_pct:.1f}% ({used_gb:.1f} / {total_gb:.1f} GB)")
    if mem_pct >= 85.0:
        st.warning("メモリ使用率が高くなっています。dxを大きくするか並列数を下げてください。")
    st.button("リソース表示を更新", use_container_width=True)

    if sim_dir.exists():
        st.divider()
        st.subheader("外部ツール連携")
        if st.button("ParaView で開く (メッシュ / 結果)", use_container_width=True):
            foam_file = sim_dir / "simulation.foam"
            foam_file.touch(exist_ok=True)
            subprocess.Popen(["env", "LIBGL_ALWAYS_SOFTWARE=1", "paraview", "simulation.foam"], cwd=sim_dir)
            st.toast("ParaView を起動しました。")

# ==========================================
# メイン画面：3タブ構成
# ==========================================
tab_mesh, tab_physics, tab_monitor = st.tabs([
    "1. 形状・メッシュ設定",
    "2. 気流・ソルバー設定",
    "3. 計算モニタ・結果可視化",
])

# --- タブ1：形状・メッシュ設定 ---
with tab_mesh:
    if is_onera:
        st.info("現在は「3D チュートリアル (ONERA M6)」モードが選択されています。HiSA公式の Plot3D 構造格子 (m6wing) を変換して使用します。")
        st.markdown("左サイドバーの **「Step 1: メッシュのみ生成」** を押すと、`setupMesh` により格子変換・パッチ結合が実行されます。")
    elif not is_3d_stl:
        st.info("現在は「2D NACA翼型 (テンプレート)」モードが選択されています。既存の NACA メッシュが使用されます。")
        st.markdown("任意の3D形状を解析したい場合は、左サイドバーで **「3D STL自動メッシュ」** に切り替えてください。")
    else:
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.subheader("3D STLファイル入力")
            uploaded_stl = st.file_uploader("解析対象のSTLファイル (.stl)", type=["stl"])
            if uploaded_stl is not None:
                _stl_sig = f"{uploaded_stl.name}_{uploaded_stl.size}"
                if st.session_state.get("last_uploaded_stl_sig") != _stl_sig:
                    st.session_state["last_uploaded_stl_sig"] = _stl_sig
                    if (Path(f"./{case_name}/simulation")).exists() or (Path(f"./{case_name}/mesh")).exists():
                        st.session_state["auto_case_name"] = get_next_available_case_name("run_case_stl")
                        st.rerun()
            stl_unit = st.selectbox("STLの単位系", ["m (メートル)", "mm (ミリメートル)"], key="cfg_stl_unit")
            stl_rot_label = st.selectbox(
                "元STLのノーズ(先端)の向き → 自動で上流(-X)へ向けます",
                [
                    "そのまま (すでにノーズが -X 向き)",
                    "ノーズが +X 向き (前後反転 180°)",
                    "ノーズが +Z 向き (ZアップCADで上向き作成)",
                    "ノーズが -Z 向き (ZアップCADで下向き作成)",
                    "ノーズが +Y 向き (YアップCADで上向き作成)",
                    "ノーズが -Y 向き (YアップCADで下向き作成)",
                ],
                help="どの軸向きで作られたSTLでも、ノーズが赤い矢印(上流 -X)と向かい合うように自動回転します。",
                key="cfg_stl_rot_label",
            )
            rot_map = {
                "そのまま (すでにノーズが -X 向き)": "none",
                "ノーズが +X 向き (前後反転 180°)": "pos_x_to_neg_x",
                "ノーズが +Z 向き (ZアップCADで上向き作成)": "pos_z_to_neg_x",
                "ノーズが -Z 向き (ZアップCADで下向き作成)": "neg_z_to_neg_x",
                "ノーズが +Y 向き (YアップCADで上向き作成)": "pos_y_to_neg_x",
                "ノーズが -Y 向き (YアップCADで下向き作成)": "neg_y_to_neg_x",
            }
            effective_stl_bytes = None
            effective_stl_name = None
            _stl_is_new_upload = False
            if uploaded_stl is not None:
                effective_stl_bytes = uploaded_stl.getvalue()
                effective_stl_name = uploaded_stl.name
                _stl_is_new_upload = True
            else:
                _saved_bytes = None
                if st.session_state.get("_loaded_stl_case") == case_name:
                    _saved_bytes = st.session_state.get("_loaded_stl_bytes")
                if _saved_bytes is None:
                    _saved_bytes = case_config.load_source_stl(Path(f"./{case_name}"))
                if _saved_bytes is not None:
                    effective_stl_bytes = _saved_bytes
                    effective_stl_name = (
                        st.session_state.get("_loaded_stl_name")
                        if st.session_state.get("_loaded_stl_case") == case_name
                        else None
                    ) or "original.stl"
            if uploaded_stl is not None:
                st.success(f"読み込み完了: {uploaded_stl.name} ({uploaded_stl.size / 1024:.1f} KB)")
            elif effective_stl_bytes is not None:
                st.info(f"ケース保存済みの元STLを使用中: {effective_stl_name} ({len(effective_stl_bytes) / 1024:.1f} KB)")
            else:
                st.warning("Step 1 を実行する前に STL ファイルをアップロードしてください。")

        with col_m2:
            st.subheader("背景格子 & snappyHexMesh パラメータ")
            domain_shape_label = st.radio(
                "計算領域の形状 (blockMesh)",
                ["直方体 (Box)", "円柱 (O-grid / 5ブロック)"],
                horizontal=True,
                help="ロケットや飛翔体など軸対称に近い形状では「円柱 (O-grid)」を選ぶとセル数を約30〜40%削減できます。",
                key="cfg_domain_shape_label",
            )
            domain_shape_code = "ogrid" if "O-grid" in domain_shape_label else "box"
            half_model = st.checkbox(
                "半周メッシュにする（Z=0 対称カット・セル数と負荷を約50%削減）",
                help="左右対称機体（横滑り角 β=0°）の場合、Z>=0 の半周のみ解析し対称境界(symmetryPlane)と基準面積Arefの1/2補正を自動適用します。",
                key="cfg_half_model",
            )
            if "stl_roll_deg" not in st.session_state:
                st.session_state["stl_roll_deg"] = 0.0
            st.markdown("**機体ロール角（X軸まわり・フィン回避用）**")
            _rc1, _rc2, _rc3 = st.columns(3)
            if _rc1.button("0° (+)", use_container_width=True, key="btn_roll_0"):
                st.session_state["stl_roll_deg"] = 0.0
            if _rc2.button("45° (×)", use_container_width=True, key="btn_roll_45"):
                st.session_state["stl_roll_deg"] = 45.0
            if _rc3.button("90°", use_container_width=True, key="btn_roll_90"):
                st.session_state["stl_roll_deg"] = 90.0
            stl_roll_deg = st.number_input(
                "ロール回転角 [°]（ノーズ向き調整後に原点 X 軸まわりへ適用）",
                min_value=-180.0,
                max_value=180.0,
                step=5.0,
                format="%.1f",
                key="stl_roll_deg",
                help="半周メッシュで Z=0 対称面にフィンが重なる場合は 45.0°（×配置）にします。機体軸が Y=0, Z=0 上なら Aref / lRef / CofR の変更は不要です。",
            )
            show_sym_plane = st.checkbox(
                "プレビューに Z=0 対称面を表示",
                key="show_sym_plane",
            )

            domain_scale = st.slider("計算領域の倍率 (物体全長 L 基準)", min_value=5, max_value=30, key="cfg_domain_scale")
            base_cell_size = st.number_input(
                "基本セルサイズ dx [m]", min_value=0.001, step=0.010, format="%.3f", key="cfg_base_cell_size"
            )
            c_s1, c_s2 = st.columns(2)
            with c_s1:
                surf_min_level = st.slider("表面細分化 (Min)", min_value=1, max_value=6, key="cfg_surf_min_level")
            with c_s2:
                surf_max_level = st.slider("表面細分化 (Max)", min_value=1, max_value=7, key="cfg_surf_max_level")

            with st.expander("詳細メッシュ設定（境界層・後流細分化）", expanded=False):
                n_layers = st.number_input("境界層数 (nSurfaceLayers)", min_value=0, max_value=20, key="cfg_n_layers")
                expansion_ratio = st.number_input("境界層膨張率", min_value=1.05, max_value=1.50, step=0.05, key="cfg_expansion_ratio")
                wake_level = st.slider("後流(Wake)細分化レベル", min_value=0, max_value=5, key="cfg_wake_level")
                use_polyhedral = st.checkbox(
                    "ポリヘドラルメッシュに変換する (polyDualMesh)",
                    help="snappyHexMesh後の格子を多面体メッシュへ双対変換し、斜め衝撃波での数値拡散を抑えます（※有効時は境界層数を0にしてください）。",
                    key="cfg_use_polyhedral",
                )
                enable_amr = st.checkbox(
                    "衝撃波AMRを有効にする (dynamicRefineFvMesh)",
                    help="計算中に圧力勾配(|∇p|)が大きい衝撃波・膨張波付近のセルだけを自動で最大2段階細分化します。",
                    key="cfg_enable_amr",
                )

        # --- メッシュ生成前の 3D 領域＆STL プレビュー ---
        if effective_stl_bytes is not None:
            st.divider()
            p_head1, p_head2 = st.columns([3, 1])
            with p_head1:
                st.subheader("メッシュ生成前の3D配置プレビュー (STL × 計算領域)")
            with p_head2:
                view_mode = st.radio(
                    "表示範囲",
                    ["計算領域全体", "機体周辺拡大"],
                    horizontal=True,
                    label_visibility="collapsed",
                )

            fig_prev, dims_m, grid_summary = build_domain_stl_preview(
                stl_bytes=effective_stl_bytes,
                is_mm=stl_unit.startswith("mm"),
                stl_rotation=rot_map[stl_rot_label],
                domain_shape=domain_shape_code,
                domain_scale=float(domain_scale),
                base_dx=float(base_cell_size),
                show_full_domain=(view_mode == "計算領域全体"),
                roll_deg=float(stl_roll_deg),
                show_symmetry_plane=bool(show_sym_plane),
            )
            st.caption(
                f"**変換後寸法 (X × Y × Z):** `{dims_m[0]:.4f} m × {dims_m[1]:.4f} m × {dims_m[2]:.4f} m` ｜ **{grid_summary}**"
            )
            st.plotly_chart(fig_prev, use_container_width=True)

# --- タブ2：気流・ソルバー設定 ---
with tab_physics:
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.subheader("一様流・境界条件")
        mach = st.number_input("マッハ数 (Mach)", min_value=0.1, max_value=10.0, step=0.1, key="cfg_mach")
        aoa_deg = st.number_input("迎角 AoA [deg]", min_value=-30.0, max_value=30.0, step=0.5, key="cfg_aoa_deg")
        pressure = st.number_input("静圧 p [Pa]", min_value=100.0, step=1000.0, key="cfg_pressure")
        temperature = st.number_input("静温 T [K]", min_value=50.0, step=10.0, key="cfg_temperature")

        gamma = 1.4
        R = 287.05
        sound_speed = math.sqrt(gamma * R * temperature)
        u_mag = mach * sound_speed
        aoa_rad = math.radians(aoa_deg)
        ux = u_mag * math.cos(aoa_rad)
        uy = u_mag * math.sin(aoa_rad)

        st.info(f"流入速度ベクトル: Ux = {ux:.2f} m/s, Uy = {uy:.2f} m/s (音速 a = {sound_speed:.1f} m/s)")

    with col_p2:
        st.subheader("ソルバー・並列実行設定")
        end_time = st.number_input("最大ステップ数 (endTime)", min_value=10, max_value=100000, step=100, key="cfg_end_time")

        max_cpus = os.cpu_count() or 8
        n_procs = st.number_input(
            f"並列コア数 (MPI / 検出論理コア数: {max_cpus})",
            min_value=1,
            max_value=max_cpus,
            step=1,
            disabled=not (is_3d_stl or is_onera),
            help="2以上に設定すると decomposePar + mpirun で並列計算を実行します（3D STLモード有効）。",
            key="cfg_n_procs",
        )
        if not (is_3d_stl or is_onera):
            n_procs = 1

# --- タブ3：計算モニタ・結果可視化 ---
with tab_monitor:
    col_top1, col_top2 = st.columns([3, 1])
    with col_top1:
        status_area = st.empty()
    with col_top2:
        if st.button("⏹️ 解析を中断する (Stop)", use_container_width=True, key="tab_stop_btn"):
            ok, msg = stop_active_process()
            if ok:
                status_area.warning(msg)
            else:
                status_area.info(msg)
    monitor_progress_area = st.empty()
    if get_active_process() is not None and not (run_btn or mesh_btn):
        status_area.info("⏳ バックグラウンドで解析が実行中です。ブラウザを閉じても計算は継続します（「リソース表示を更新」または F5 で最新ログを再読込）。")

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        st.subheader("残差推移 (log10 Residual)")
        chart_res_area = st.empty()
    with col_g2:
        st.subheader("空力係数推移 (Cl / Cd)")
        chart_coeff_area = st.empty()

    st.subheader("実行ログ (スクロール表示 / 最新500行)")
    log_box = st.container(height=400)
    log_area = log_box.empty()

    if not (run_btn or mesh_btn):
        log_hisa = sim_dir / "log.hisa"
        log_mesh = sim_dir / "log.snappyHexMesh"
        if log_hisa.exists():
            past_lines = log_hisa.read_text(encoding="utf-8", errors="ignore").splitlines()
            df_past = parse_hisa_residuals(past_lines)
            if not df_past.empty:
                chart_res_area.line_chart(df_past.apply(lambda s: np.log10(s)))
            log_area.code("\n".join(past_lines[-500:]), language="text")

            df_coeff = load_latest_force_coeffs(sim_dir)
            if df_coeff is not None and not df_coeff.empty:
                target_cols = [c for c in ["Cd", "Cl", "CmPitch", "CmRoll"] if c in df_coeff.columns]
                if target_cols:
                    chart_coeff_area.line_chart(df_coeff[target_cols])
                    latest = df_coeff.iloc[-1]
                    m_cols = st.columns(len(target_cols))
                    for idx, col_name in enumerate(target_cols):
                        m_cols[idx].metric(label=f"最終 {col_name}", value=f"{latest[col_name]:.5f}")
            else:
                chart_coeff_area.info("forceCoeffs のデータはありません。")
        elif log_mesh.exists():
            mesh_lines = log_mesh.read_text(encoding="utf-8", errors="ignore").splitlines()
            log_area.code("\n".join(mesh_lines[-500:]), language="text")
            chart_res_area.info("メッシュ生成が完了しています。Step 2 で流体解析を実行すると残差グラフが表示されます。")
            chart_coeff_area.info("流体解析完了後に空力係数グラフが表示されます。")
        else:
            chart_res_area.info("解析を開始すると残差の収束グラフがリアルタイム描画されます。")
            chart_coeff_area.info("計算完了後に空力係数グラフが表示されます。")
            log_area.code("待機中...", language="text")

# ==========================================
# 実行ハンドラ（メッシュ単体生成 & 解析実行）
# ==========================================
def _persist_current_case_config(save_stl: bool = True, notify: bool = False) -> None:
    _cn = case_name.strip()
    if not _cn:
        if notify:
            sidebar_cfg_notice_area.warning("出力フォルダ名を入力してください。")
        return
    _cur_shadow = st.session_state.setdefault("_cfg_shadow", {})
    _widgets = {}
    for _k, _def, _kind, _rule in _CFG_SPEC:
        if _k in st.session_state:
            _cur_shadow[_k] = _coerce_cfg_value(st.session_state[_k], _def, _kind, _rule)
        _widgets[_k] = _cur_shadow.get(_k, _def)
    _payload = {"widgets": _widgets}
    _eff_bytes = globals().get("effective_stl_bytes")
    _eff_name = globals().get("effective_stl_name")
    _is_new = bool(globals().get("_stl_is_new_upload", False))
    if _eff_name:
        _payload["stl_filename"] = _eff_name
    _target_dir = Path(f"./{_cn}")
    case_config.save_case_config(_target_dir, _payload)
    _stl_saved = False
    if save_stl and _eff_bytes is not None:
        if _is_new or not (_target_dir / case_config.SOURCE_STL_REL).exists():
            case_config.save_source_stl(_target_dir, _eff_bytes)
            st.session_state["_loaded_stl_case"] = _cn
            st.session_state["_loaded_stl_bytes"] = _eff_bytes
            st.session_state["_loaded_stl_name"] = _eff_name or "original.stl"
            _stl_saved = True
    if notify:
        _note = "（元STLも保存）" if _stl_saved else ""
        sidebar_cfg_notice_area.success(f"`{_cn}/case_config.json` に保存しました{_note}")


if _do_save_cfg:
    _persist_current_case_config(save_stl=True, notify=True)

resource_guard.render_resource_safety_panel(Path(f"./{case_name}/simulation"), int(n_procs))
common_params = {
    "UX": f"{ux:.4f}",
    "UY": f"{uy:.4f}",
    "PRESSURE": f"{pressure:.1f}",
    "TEMPERATURE": f"{temperature:.2f}",
    "END_TIME": str(int(end_time)),
    "N_PROCS": str(int(n_procs)),
    "USE_POLY": "1" if locals().get("use_polyhedral", False) else "0",
    "ENABLE_AMR": "1" if locals().get("enable_amr", False) else "0",
    "AMR_MAX_CELLS": "4500000",
}

if is_3d_stl:
    common_params.update({
        "SURF_MIN_LEVEL": str(min(surf_min_level, surf_max_level)),
        "SURF_MAX_LEVEL": str(surf_max_level),
        "ADD_LAYERS": "true" if n_layers > 0 else "false",
        "N_LAYERS": str(int(n_layers)),
        "EXPANSION_RATIO": f"{expansion_ratio:.2f}",
        "WAKE_LEVEL": str(int(wake_level)),
    })




def prepare_onera_params(work_dir: Path, params: dict):
    """ONERA M6 チュートリアルに気流条件・終了ステップ・並列数を書き込む"""
    sim = work_dir / "simulation"
    fsc = sim / "0.org/include/freestreamConditions"
    if fsc.exists():
        txt = fsc.read_text(encoding="utf-8")
        txt = re.sub(r"U\s+\([^)]+\);", f"U             ( {params['UX']} {params['UY']} 0.0 );", txt)
        txt = re.sub(r"p\s+[0-9.eE+-]+;", f"p             {params['PRESSURE']};", txt)
        txt = re.sub(r"T\s+[0-9.eE+-]+;", f"T             {params['TEMPERATURE']};", txt)
        fsc.write_text(txt, encoding="utf-8")

    cd = sim / "system/controlDict"
    if cd.exists():
        cd_txt = cd.read_text(encoding="utf-8")
        cd_txt = re.sub(r"endTime\s+[0-9.eE+-]+;", f"endTime         {params['END_TIME']};", cd_txt)
        cd.write_text(cd_txt, encoding="utf-8")

    dpd = sim / "system/decomposeParDict"
    if dpd.exists():
        dpd_txt = dpd.read_text(encoding="utf-8")
        dpd_txt = re.sub(r"numberOfSubdomains\s+\d+;", f"numberOfSubdomains {params['N_PROCS']};", dpd_txt)
        dpd.write_text(dpd_txt, encoding="utf-8")

if mesh_btn and is_onera:
    log_buffer = []
    side_bar = sidebar_progress_area.progress(0.1, text="ONERA M6 メッシュ生成中...")
    mon_bar = monitor_progress_area.progress(0.1, text="setupMesh を実行しています...")
    def stream_onera_mesh(line: str):
        log_buffer.append(line)
        log_area.code("\n".join(log_buffer[-500:]), language="text")
    try:
        _persist_current_case_config(save_stl=False)
        execute_workflow(
            template_dir="./hisa_3d_tutorials/oneraM6",
            work_dir=f"./{case_name}",
            params=common_params,
            log_callback=stream_onera_mesh,
            script_name="./setupMesh",
            reuse_existing_dir=False, require_new_dir=True,
            stl_config=None,
        )
        side_bar.progress(1.0, text="メッシュ生成完了 (100%)")
        mon_bar.progress(1.0, text="メッシュ生成完了 (100%)")
        status_area.success("ONERA M6 のメッシュ生成が完了しました！Step 2 で流体解析を実行してください。")
        st.rerun()
    except Exception as e:
        side_bar.progress(1.0, text="エラー停止")
        mon_bar.progress(1.0, text="エラー停止")
        status_area.error(f"❌ メッシュ生成エラー — {e}")

if mesh_btn and is_3d_stl:
    if uploaded_stl is None:
        status_area.error("「1. 形状・メッシュ設定」タブで STL ファイルをアップロードしてください。")
    else:
        log_buffer = []
        mesh_start_ts = time.time()
        side_bar = sidebar_progress_area.progress(0.05, text="メッシュ準備中 (5%)...")
        mon_bar = monitor_progress_area.progress(0.05, text="メッシュ生成を準備しています (5%)...")

        def update_mesh_progress(pct: float, msg: str):
            u_gb, t_gb, m_pct = get_memory_status()
            mem_tag = f" | RAM: {m_pct:.0f}% ({u_gb:.1f}/{t_gb:.1f}GB)"
            eta_tag = format_eta_tag(mesh_start_ts, pct)
            side_bar.progress(pct, text=f"{msg} ({int(pct * 100)}%){eta_tag}{mem_tag}")
            mon_bar.progress(pct, text=f"{msg} ({int(pct * 100)}%){eta_tag}{mem_tag}")

        def stream_mesh_log(line: str):
            log_buffer.append(line)
            log_area.code("\n".join(log_buffer[-500:]), language="text")

            s = line.strip()
            if "1. blockMesh" in s:
                update_mesh_progress(0.15, "1/4: 背景格子生成 (blockMesh)")
            elif "2. surfaceFeatureExtract" in s:
                update_mesh_progress(0.30, "2/4: 特徴エッジ抽出")
            elif "3. 並列メッシュ生成" in s or "3. 単一コアメッシュ生成" in s:
                update_mesh_progress(0.45, "3/4: snappyHexMesh 開始")
            elif "Refinement phase" in s or "Castellated mesh" in s:
                update_mesh_progress(0.55, "3/4: セル細分化・切り出し中")
            elif "Morphing phase" in s or "Snapping to surfaces" in s:
                update_mesh_progress(0.70, "3/4: 表面スナップ処理中")
            elif "Layer addition" in s or "Adding layers" in s:
                update_mesh_progress(0.82, "3/4: 境界層メッシュ追加中")
            elif "reconstructParMesh" in s:
                update_mesh_progress(0.90, "並列メッシュ結合中")
            elif "4. checkMesh" in s:
                update_mesh_progress(0.95, "4/4: メッシュ品質チェック (checkMesh)")

        status_area.info(f"3Dメッシュを生成中です ({n_procs} コア並列)... (`./{case_name}`)")
        try:
            _persist_current_case_config(save_stl=True)
            stl_cfg = {
                "stl_bytes": effective_stl_bytes,
                "is_mm": stl_unit.startswith("mm"),
                "domain_shape": domain_shape_code,
                "half_model": half_model,
                "domain_scale": float(domain_scale),
                "base_dx": float(base_cell_size),
                "stl_rotation": rot_map[stl_rot_label],
                "roll_deg": float(stl_roll_deg),
            }
            execute_workflow(
                template_dir="./template_stl_3d",
                work_dir=f"./{case_name}",
                params=common_params,
                log_callback=stream_mesh_log,
                script_name="./runMesh",
                reuse_existing_dir=False, require_new_dir=True,
                stl_config=stl_cfg, aero_ref_config=aero_ref_cfg,
            )
            update_mesh_progress(1.0, "メッシュ生成完了")
            status_area.success("3Dメッシュの生成が完了しました！左サイドバーから ParaView で確認するか、Step 2 で解析を実行してください。")
            st.rerun()
        except Exception as e:
            side_bar.progress(1.0, text="エラー停止")
            mon_bar.progress(1.0, text="エラー停止")
            status_area.error(f"❌ メッシュ生成エラー — {e}")

if bg_run_btn:
    tpl_dir = "./hisa_3d_tutorials/oneraM6" if is_onera else ("./template_stl_3d" if is_3d_stl else "./template_case")
    try:
        _persist_current_case_config(save_stl=True)
        execute_workflow(
            template_dir=tpl_dir,
            work_dir=f"./{case_name}",
            params=common_params,
            log_callback=None,
            script_name="./runSim",
            reuse_existing_dir=(is_3d_stl or is_onera),
            stl_config=None,
            detach=True, aero_ref_config=aero_ref_cfg,
        )
        status_area.success(
            f"🚀 バックグラウンドで解析を開始しました（ケース: `./{case_name}/simulation`）。\n"
            "メモリを節約するため、このままブラウザのタブを閉じても、ターミナルで Ctrl+C して Streamlit を終了しても計算は継続します。"
        )
        st.rerun()
    except Exception as e:
        status_area.error(f"バックグラウンド起動エラー: {e}")

if run_btn:
    log_buffer = []
    step_counter = [0]
    total_steps = max(1, int(end_time))
    sim_start_ts = time.time()
    first_step_info = [None, None]  # [最初のTime, その時刻]

    side_bar = sidebar_progress_area.progress(0.02, text="解析準備中 (2%)...")
    mon_bar = monitor_progress_area.progress(0.02, text="ソルバーを初期化しています (2%)...")

    def stream_sim_log(line: str):
        log_buffer.append(line)
        log_area.code("\n".join(log_buffer[-500:]), language="text")
        s = re.sub(r"^\[[^\]]+\]\s*", "", line.strip())
        if s.startswith("Time ="):
            try:
                cur_t = float(s.split("=")[1].strip())
                now_ts = time.time()
                if first_step_info[0] is None:
                    first_step_info[0] = cur_t
                    first_step_info[1] = now_ts

                pct = min(0.98, max(0.02, cur_t / total_steps))
                eta_tag = ""
                done_steps = cur_t - first_step_info[0]
                if done_steps >= 2 and total_steps > cur_t:
                    sec_per_step = (now_ts - first_step_info[1]) / done_steps
                    rem_sec = max(0, int(sec_per_step * (total_steps - cur_t)))
                    eta_dt = datetime.now() + timedelta(seconds=rem_sec)
                    mins, secs = divmod(rem_sec, 60)
                    hours, mins = divmod(mins, 60)
                    rem_str = f"{hours}時間{mins:02d}分" if hours > 0 else f"{mins}分{secs:02d}秒"
                    eta_tag = f" | 残り約 {rem_str} (終了予定 {eta_dt.strftime('%H:%M')})"

                u_gb, t_gb, m_pct = get_memory_status()
                label = (
                    f"解析実行中: Step {int(cur_t)} / {total_steps} ({int(pct * 100)}%)"
                    f"{eta_tag} | RAM: {m_pct:.0f}% ({u_gb:.1f}/{t_gb:.1f}GB)"
                )
                side_bar.progress(pct, text=label)
                mon_bar.progress(pct, text=label)
            except ValueError:
                pass

            step_counter[0] += 1
            if step_counter[0] % 5 == 0:
                df_res = parse_hisa_residuals(log_buffer)
                if not df_res.empty:
                    chart_res_area.line_chart(df_res.apply(lambda s: np.log10(s)))
                try:
                    _live_sim_dir = Path(f"./{case_name}") / "simulation"
                    df_coeff_live = load_latest_force_coeffs(_live_sim_dir)
                    if df_coeff_live is not None and not df_coeff_live.empty:
                        live_cols = [c for c in ["Cd", "Cl", "CmPitch", "CmRoll"] if c in df_coeff_live.columns]
                        if live_cols:
                            chart_coeff_area.line_chart(df_coeff_live[live_cols])
                except Exception:
                    # 書き込み途中の競合やファイル未生成でも計算監視を止めない
                    pass
        elif "reconstructPar" in s:
            side_bar.progress(0.99, text="並列結果を結合中 (99%)...")
            mon_bar.progress(0.99, text="並列結果を結合中 (99%)...")

    proc_label = f" ({n_procs} コア並列)" if (is_3d_stl or is_onera) and n_procs > 1 else ""
    status_area.info(f"流体解析を実行中です{proc_label}... (`./{case_name}`)")
    try:
        if is_onera:
            tpl_dir = "./hisa_3d_tutorials/oneraM6"
            prepare_onera_params(Path(f"./{case_name}"), common_params)
        elif is_3d_stl:
            tpl_dir = "./template_stl_3d"
        else:
            tpl_dir = "./template_case"
        _persist_current_case_config(save_stl=True)
        execute_workflow(
            template_dir=tpl_dir,
            work_dir=f"./{case_name}",
            params=common_params,
            log_callback=stream_sim_log,
            script_name="./runSim",
            reuse_existing_dir=(is_3d_stl or is_onera),
            stl_config=None,
            aero_ref_config=aero_ref_cfg,
        )
        side_bar.progress(1.0, text="解析完了 (100%)")
        mon_bar.progress(1.0, text="解析完了 (100%)")
        status_area.success(f"すべての計算が正常に完了しました！結果フォルダ: `./{case_name}/simulation`")
        st.rerun()
    except Exception as e:
        side_bar.progress(1.0, text="エラー停止")
        mon_bar.progress(1.0, text="エラー停止")
        status_area.error(f"❌ 解析実行エラー — {e}")
