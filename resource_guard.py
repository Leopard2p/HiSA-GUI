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

def render_resource_safety_panel(sim_dir: Path, n_procs: int):
    sys_info = get_system_resources()
    n_cells = get_mesh_cell_count(sim_dir)

    st.markdown("### 🛡️ リソース予測・ハードウェア負荷診断")
    col1, col2, col3 = st.columns(3)

    if n_cells is not None:
        est_mem_gb = (n_cells * 3.2 / (1024 ** 2)) + 0.3 + (0.08 * n_procs)
        mem_ratio = (est_mem_gb / sys_info["mem_total_gb"]) * 100.0
        col1.metric("総メッシュセル数", f"{n_cells:,} cells")
        col2.metric(
            "予想ピークメモリ消費量",
            f"{est_mem_gb:.1f} GB",
            delta=f"上限 {sys_info['mem_total_gb']:.1f} GB 中 {mem_ratio:.0f}%",
            delta_color="inverse",
        )
    else:
        est_mem_gb = None
        mem_ratio = 0.0
        col1.metric("総メッシュセル数", "未生成")
        col2.metric("予想ピークメモリ消費量", "— GB")

    core_ratio = (n_procs / sys_info["logical_cores"]) * 100.0
    col3.metric(
        "並列コア使用率",
        f"{n_procs} / {sys_info['logical_cores']} コア",
        delta=f"論理コアの {core_ratio:.0f}%",
        delta_color="off",
    )

    warnings, dangers = [], []
    if est_mem_gb is not None:
        if mem_ratio >= 85.0:
            dangers.append(f"**【メモリ危険】** 予想消費量（{est_mem_gb:.1f} GB）が利用可能RAM（{sys_info['mem_total_gb']:.1f} GB）の {mem_ratio:.0f}% に達します。")
        elif mem_ratio >= 65.0:
            warnings.append(f"**【メモリ注意】** 予想消費量（{est_mem_gb:.1f} GB）がRAMの {mem_ratio:.0f}% を占めます。")

    if core_ratio > 75.0:
        dangers.append(f"**【CPU熱・電力危険】** 論理コアの {core_ratio:.0f}%（{n_procs}並列）を使用します。推奨上限は **{max(1, int(sys_info['logical_cores'] * 0.5))}〜{max(1, int(sys_info['logical_cores'] * 0.65))} コア** です。")
    elif core_ratio > 50.0:
        warnings.append(f"**【CPU負荷注意】** 論理コアの {core_ratio:.0f}%（{n_procs}並列）を使用します。放熱を確保してください。")

    if dangers:
        for msg in dangers:
            st.error(msg)
    elif warnings:
        for msg in warnings:
            st.warning(msg)
    else:
        st.success(f"✅ **安全圏です：** メモリ・CPUコア負荷ともに余裕があります（推奨並列上限: {max(1, int(sys_info['logical_cores'] * 0.5))} コア）。")
