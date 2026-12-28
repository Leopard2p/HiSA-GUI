import os
import re
import subprocess
from pathlib import Path
import streamlit as st

def get_system_resources() -> dict:
    mem_total_gb = 16.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(re.search(r"\d+", line).group())
                    mem_total_gb = kb / (1024 ** 2)
                    break
    except Exception:
        pass

    logical_cores = os.cpu_count() or 4
    physical_cores = max(1, logical_cores // 2)
    try:
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        cores_per_socket = re.search(r"Core\(s\) per socket:\s*(\d+)", out)
        sockets = re.search(r"Socket\(s\):\s*(\d+)", out)
        if cores_per_socket and sockets:
            physical_cores = int(cores_per_socket.group(1)) * int(sockets.group(1))
    except Exception:
        pass

    return {
        "mem_total_gb": mem_total_gb,
        "logical_cores": logical_cores,
        "physical_cores": physical_cores,
    }

def get_mesh_cell_count(sim_dir: Path) -> int | None:
    for log_name in ["log.checkMesh", "log.snappyHexMesh", "log.blockMesh"]:
        log_path = sim_dir / log_name
        if log_path.exists():
            text = log_path.read_text(encoding="utf-8", errors="ignore")
            matches = re.findall(r"cells:\s*(\d+)", text)
            if matches:
                return int(matches[-1])
    owner_path = sim_dir / "constant" / "polyMesh" / "owner"
    if owner_path.exists():
        with open(owner_path, "r", encoding="utf-8", errors="ignore") as f:
            for _ in range(40):
                line = f.readline()
                if not line:
                    break
                m = re.search(r"nCells:(\d+)", line)
                if m:
                    return int(m.group(1))
    return None

def render_resource_safety_panel(sim_dir: Path, n_procs: int, lang: str = "ja"):
    en = lang == "en"
    sys_info = get_system_resources()
    n_cells = get_mesh_cell_count(sim_dir)
    st.markdown("### 🛡️ Resource Estimate & Load Check" if en else "### 🛡️ リソース予測・ハードウェア負荷診断")
    c1, c2, c3 = st.columns(3)
    if n_cells is not None:
        est = (n_cells * 3.2 / (1024 ** 2)) + 0.3 + (0.08 * n_procs)
        mr = (est / sys_info["mem_total_gb"]) * 100.0
        c1.metric("Total Mesh Cells" if en else "総メッシュセル数", f"{n_cells:,} cells")
        d = f"{mr:.0f}% of {sys_info['mem_total_gb']:.1f} GB RAM" if en else f"上限 {sys_info['mem_total_gb']:.1f} GB 中 {mr:.0f}%"
        c2.metric("Est. Peak Memory" if en else "予想ピークメモリ消費量", f"{est:.1f} GB", delta=d, delta_color="inverse")
    else:
        est, mr = None, 0.0
        c1.metric("Total Mesh Cells" if en else "総メッシュセル数", "Not generated" if en else "未生成")
        c2.metric("Est. Peak Memory" if en else "予想ピークメモリ消費量", "— GB")
    lc = sys_info["logical_cores"]
    cr = (n_procs / lc) * 100.0
    c3.metric("Parallel Core Usage" if en else "並列コア使用率",
        f"{n_procs} / {lc} cores" if en else f"{n_procs} / {lc} コア",
        delta=f"{cr:.0f}% of logical cores" if en else f"論理コアの {cr:.0f}%", delta_color="off")
    rlo, rhi = max(1, int(lc * 0.5)), max(1, int(lc * 0.65))
    warns, dangers = [], []
    if est is not None:
        if mr >= 85.0: dangers.append(f"**[Memory Critical]** Est. {est:.1f} GB ({mr:.0f}% of {sys_info['mem_total_gb']:.1f} GB)." if en else f"**【メモリ危険】** 予想消費量（{est:.1f} GB）が利用可能RAM（{sys_info['mem_total_gb']:.1f} GB）の {mr:.0f}% に達します。")
        elif mr >= 65.0: warns.append(f"**[Memory Warning]** Est. {est:.1f} GB ({mr:.0f}% of RAM)." if en else f"**【メモリ注意】** 予想消費量（{est:.1f} GB）がRAMの {mr:.0f}% を占めます。")
    if cr > 75.0: dangers.append(f"**[CPU Risk]** {cr:.0f}% of logical cores ({n_procs} MPI). Rec max: **{rlo}-{rhi} cores**." if en else f"**【CPU熱・電力危険】** 論理コアの {cr:.0f}%（{n_procs}並列）を使用します。推奨上限は **{rlo}〜{rhi} コア** です。")
    elif cr > 50.0: warns.append(f"**[CPU Warning]** {cr:.0f}% of logical cores ({n_procs} MPI). Ensure cooling." if en else f"**【CPU負荷注意】** 論理コアの {cr:.0f}%（{n_procs}並列）を使用します。放熱を確保してください。")
    for m in dangers: st.error(m)
    if not dangers:
        for m in warns: st.warning(m)
    if not dangers and not warns: st.success(f"✅ **Within safe limits:** Recommended max {rlo} cores." if en else f"✅ **安全圏です：** メモリ・CPUコア負荷ともに余裕があります（推奨並列上限: {rlo} コア）。")
