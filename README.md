# HiSA-GUI

WSL2 (Ubuntu) + OpenFOAM + HiSA 環境で、圧縮性流体解析のケース作成・実行・監視をブラウザ (Streamlit) から操作する教育用 GUI です。

## 1. 主な機能と解析モード

- `2D NACA翼型 (テンプレート)`: 初回動作確認向け。低負荷で実行可能
- `3D STL自動メッシュ`: `blockMesh` + `snappyHexMesh` で任意 STL を自動メッシュ化 (ロール角回転・半周対称カット・O-grid 領域対応)
- `3D チュートリアル (ONERA M6)`: 同梱の Plot3D データ (`m6wing`) を `gmshToFoam` で変換して解析
- 設定の永続化: `case_config.json` に条件を保存し、元 STL (`source_stl/original.stl`) もケース内に保持
- 監視と可視化: 残差グラフ (`log.hisa`)、空力係数 (`Cd` / `Cl` / `CmPitch` / `CmRoll`)、バックグラウンド実行、ParaView 連携

## 2. 動作環境・事前準備

- OS: Windows 10/11 + WSL2 (Ubuntu 22.04 / 24.04 など) またはネイティブ Linux
- CFD: OpenFOAM (OpenCFD 版 v2312 で動作確認) + HiSA ソルバー
- 任意: ParaView (WSL2 側で `paraview` コマンドから起動できる環境)

OpenFOAM 環境を読み込んだターミナルで、以下が解決できることを確認してください。

```bash
echo $WM_PROJECT_DIR
which hisa blockMesh snappyHexMesh decomposePar reconstructPar
```

## 3. 取得と Python パッケージ導入 (6種)

最近の Ubuntu では `venv` (仮想環境) の利用を推奨します。

```bash
git clone [https://github.com/Leopard2p/HiSA-GUI.git](https://github.com/Leopard2p/HiSA-GUI.git)
cd HiSA-GUI
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

同梱 `requirements.txt` に含まれる外部パッケージ (6種):

| パッケージ | 主な用途 |
|---|---|
| `streamlit` | Web GUI 本体 |
| `numpy` | 数値計算・メッシュ座標処理 |
| `pandas` | 残差・空力係数ログ集計 |
| `plotly` | 3D STL / 計算領域プレビュー |
| `numpy-stl` | STL ファイル読み書き・回転 |
| `psutil` | 実行プロセス・リソース確認 |

## 4. 起動と 2D NACA 翼型から始める手順

まず負荷の軽い `2D NACA翼型 (テンプレート)` で疎通確認を行います。

```bash
source .venv/bin/activate
streamlit run app.py
```

表示されたローカル URL をブラウザで開き、次の順で操作します。

1. 左サイドバー **1. 解析モード選択** で `2D NACA翼型 (テンプレート)` を選択
2. **2. ケース管理** で未使用のフォルダ名 (例: `run_case_gui_01`) を確認または自動セット
3. **気流・ソルバー設定** タブでマッハ数・迎角・静圧・静温・`endTime` を設定 (2D モードは 1 コア固定)
4. **3. 実行操作** で解析を実行 (任意で `現在の設定をこのケースに保存` ボタンで `case_config.json` に保存可能)
5. **計算モニタ・結果可視化** タブで `log.hisa` の残差グラフを確認 (`postProcessing` に `coefficient.dat` が生成されるケースでは空力係数グラフも表示)

### 3D モード利用時の補足

- **3D STL自動メッシュ**: STL 単位 (m/mm)・ノーズ向き (`-X` へ自動回転)・ロール角 (0/45/90 度など)・`Z=0` 半周対称カットを設定してから **Step 1: メッシュのみ生成** を実行。完了後に Step 2 の流体解析へ進む
- **ONERA M6**: 同梱の `p3d2gmsh.py` / `expandP3dfmt.py` は `python3` で動作するため、外部 `gmsh` の追加導入は不要
- **バックグラウンド実行**: ブラウザや Streamlit を閉じても計算を継続可能。再開後はブラウザを再読込 (F5) して最新状態を確認

## 5. ParaView 連携

GUI 内の ParaView 起動ボタンは WSLg での描画崩れを避けるため、ソフトウェアレンダリング指定で以下を実行します。

```bash
env LIBGL_ALWAYS_SOFTWARE=1 paraview simulation.foam
```

- 手動で開く場合: `cd <ケース名>/simulation && env LIBGL_ALWAYS_SOFTWARE=1 paraview simulation.foam`
- 並列計算のまま開く場合: ParaView 側で Case Type を `Decomposed Case` に切替 (`reconstructPar` 済みなら `Reconstructed Case`)
- WSL 内に ParaView が未導入の場合: `paraview` をインストールするか、Windows 版 ParaView から `simulation.foam` を開く

## 6. 主要ディレクトリ構成

- `app.py` / `run_openfoam.py` / `case_config.py` / `resource_guard.py`: GUI 本体・実行制御・設定保存・リソース安全確認
- `requirements.txt`: Python 依存パッケージ一覧 (6種)
- `template_case/`: 2D NACA 翼型テンプレート (`nacaAirfoil.*`)
- `template_stl_3d/`: 3D STL 自動メッシュテンプレート (`blockMeshDict` / `snappyHexMeshDict`)
- `hisa_3d_tutorials/oneraM6/`: ONERA M6 チュートリアル一式

## 7. 出典表記・ライセンス

- 本リポジトリは **OpenFOAM** および **HiSA (High-Speed Aerodynamics)** ソルバーを利用する教育目的の GUI ラッパーです。
- `template_case/` (2D NACA 翼型) および `hisa_3d_tutorials/oneraM6/` (ONERA M6 `m6wing` データ・`p3d2gmsh.py`・`expandP3dfmt.py`) には、OpenFOAM / HiSA の公式チュートリアル等に由来するファイルが含まれます。
- 外部公開・再配布・授業配布を行う際は、OpenFOAM / HiSA および各元データのライセンス条件・著作権表示を確認し、本リポジトリの `LICENSE` および元表記を遵守してください。

---
GitHub: https://github.com/Leopard2p/HiSA-GUI
