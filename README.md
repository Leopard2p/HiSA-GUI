# HiSA-GUI

An educational browser-based GUI (Streamlit) for setting up, running, and monitoring compressible CFD simulations using OpenFOAM and HiSA on WSL2 (Ubuntu) or native Linux.

> Note: The current Streamlit UI labels are in Japanese. This README pairs key menu names with English translations.

## 1. Features and Analysis Modes

- **2D NACA Airfoil Template** (`2D NACA翼型 (テンプレート)`): Lightweight case recommended for initial verification.
- **3D STL Auto-Mesh** (`3D STL自動メッシュ`): Automatically meshes uploaded STL geometries with `blockMesh` + `snappyHexMesh` (supports unit selection, nose orientation alignment to `-X`, roll rotation, `Z=0` half-model symmetry cut, and Box/O-grid domains).
- **3D Tutorial - ONERA M6** (`3D チュートリアル (ONERA M6)`): Converts bundled Plot3D data (`m6wing`) via `gmshToFoam` and runs HiSA.
- **Case Persistence**: Saves GUI inputs to `case_config.json` and stores the original STL at `source_stl/original.stl` for easy reloading.
- **Monitoring and Visualization**: Plots residuals (`log.hisa`) and aerodynamic coefficients (`Cd`, `Cl`, `CmPitch`, `CmRoll`), supports background runs, and launches ParaView.

## 2. Requirements

- **OS**: Windows 10/11 with WSL2 (Ubuntu 22.04 / 24.04) or native Linux
- **CFD**: OpenFOAM (tested with OpenCFD v2312) and the HiSA solver
- **Optional**: ParaView (accessible via the `paraview` command on Linux / WSL2)

After sourcing your OpenFOAM environment, confirm these commands are available:

```bash
echo $WM_PROJECT_DIR
which hisa blockMesh snappyHexMesh decomposePar reconstructPar
```

## 3. Installation

Using a Python virtual environment (`venv`) is recommended on modern Ubuntu releases:

```bash
git clone [https://github.com/Leopard2p/HiSA-GUI.git](https://github.com/Leopard2p/HiSA-GUI.git)
cd HiSA-GUI
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Packages listed in `requirements.txt` (6 total):

| Package | Purpose |
|---|---|
| `streamlit` | Web GUI framework |
| `numpy` | Numerical operations and mesh coordinates |
| `pandas` | Parsing residuals and force coefficients |
| `plotly` | Interactive 3D STL and domain preview |
| `numpy-stl` | STL loading and rotation |
| `psutil` | Process and system resource monitoring |

## 4. Quick Start (2D NACA Airfoil)

Start with the lightweight 2D NACA airfoil mode to verify your setup:

```bash
source .venv/bin/activate
streamlit run app.py
```

Open the local URL printed in the terminal, then follow these steps:

1. In **1. Analysis Mode** (`1. 解析モード選択`), select `2D NACA翼型 (テンプレート)`.
2. In **2. Case Management** (`2. ケース管理`), confirm or auto-generate an unused folder name (for example, `run_case_gui_01`).
3. In the **Flow and Solver Settings** tab (`気流・ソルバー設定`), set Mach number, angle of attack, static pressure, static temperature, and `endTime` (2D mode runs on 1 core).
4. In **3. Execution** (`3. 実行操作`), start the simulation. Use the save button (`現在の設定をこのケースに保存`) at any time to write `case_config.json`.
5. In the **Monitor and Results** tab (`計算モニタ・結果可視化`), inspect residuals from `log.hisa`. When `postProcessing/.../coefficient.dat` exists, aerodynamic coefficients are plotted automatically.

### Notes for 3D Modes

- **3D STL Auto-Mesh**: Set STL units (`m`/`mm`), nose direction (rotated to `-X`), roll angle (e.g., `0`/`45`/`90` deg), and optional `Z=0` half-model cut before running **Step 1: Generate Mesh** (`Step 1: メッシュのみ生成`). Run **Step 2** after meshing completes.
- **ONERA M6**: Bundled scripts (`p3d2gmsh.py`, `expandP3dfmt.py`) run with `python3`, so a separate `gmsh` installation is not required.
- **Background Execution**: Simulations continue even if you close the browser tab or stop Streamlit. Reload the browser (`F5`) and reopen the case to inspect updated results.

## 5. ParaView Integration

To avoid rendering glitches on WSLg, the GUI launches ParaView with software rendering enabled:

```bash
env LIBGL_ALWAYS_SOFTWARE=1 paraview simulation.foam
```

- Manual launch: `cd <case_name>/simulation && env LIBGL_ALWAYS_SOFTWARE=1 paraview simulation.foam`
- Parallel cases: switch **Case Type** in ParaView to `Decomposed Case` (or `Reconstructed Case` after `reconstructPar`).
- If ParaView is not installed inside WSL2, install it on Ubuntu or open `simulation.foam` with Windows ParaView.

## 6. Repository Structure

- `app.py` / `run_openfoam.py` / `case_config.py` / `resource_guard.py`: Streamlit GUI, workflow runner, configuration persistence, and resource safety checks
- `requirements.txt`: Python dependencies (6 packages)
- `template_case/`: 2D NACA airfoil template (`nacaAirfoil.*`)
- `template_stl_3d/`: 3D STL auto-mesh template (`blockMeshDict` / `snappyHexMeshDict`)
- `hisa_3d_tutorials/oneraM6/`: ONERA M6 tutorial files

## 7. Attribution and License

- This repository is an educational GUI wrapper built around **OpenFOAM** and **HiSA (High-Speed Aerodynamics)**.
- `template_case/` (2D NACA airfoil) and `hisa_3d_tutorials/oneraM6/` (`m6wing` geometry, `p3d2gmsh.py`, and `expandP3dfmt.py`) include files derived from upstream OpenFOAM / HiSA tutorials.
- Before redistributing or using publicly in a course, verify upstream license terms and copyright notices and maintain matching license compliance (for example, by adding a `LICENSE` file if not yet present).

---
GitHub: https://github.com/Leopard2p/HiSA-GUI
