# ArUco 视频去除与纹理修复

处理同一组 Ego、左腕和右腕 RGB 视频。默认扫描 OpenCV `DICT_4X4_50`，结合标签证据、局部跟踪和残片复查生成三路成片。流程按各路的原始画面选择处理窗口，不需要手工填写时间段、相机外参或 EEF 轨迹。

## 快速开始

在 Linux 和 Python 3.12 下，从仓库根目录执行：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 .venv/bin/python aruco-restoration/video/surface_loop/run_group.py \
  /path/to/inputs ./work ./outputs
```

输入目录应包含 `ego.mp4`、`left_wrist.mp4`、`right_wrist.mp4`。工作目录存检测结果和可复用的中间产物。输出目录包含同名视频、逐路检查报告和 `source.json`。成片仅含视频流。检查报告逐帧比对分辨率、帧时间戳和帧时长，并每隔五帧复查一次仍可解码的标签。纸边残片和闪烁仍需要看连续画面。

基础路径可在 CPU 上运行。视频中能找到完整码或可靠的局部匹配时，跟踪可将修复延伸到半遮挡或出画帧。仅有很小的残片、标签长时间完全遮挡或从头到尾都没有可靠种子时，仍可能漏检。每组三路可使用独立的输入和输出目录，工作缓存按输入与配置区分。

## 可选的材质修复

`aruco-restoration/video/surface_loop/scene.json` 是已用场景的配置示例。`ids` 限定要处理的 ID。`wrist_targets` 可为各腕部指定一个重点 ID 以及 `clear` 或 `green` 材质。移植到新场景时按实际器具调整这些字段。`ego_group` 仅适用于已配准的固定机位，使用时须提供相应的 `ego.npz`，移动机位可从配置删除该字段。

- 腕部增强需要独立的 CUDA Python 环境，安装 [CoTracker3](https://github.com/facebookresearch/co-tracker) 和 [SAM2Long](https://github.com/Mark12Ding/SAM2Long/tree/d70b50a7936fec55af201244ecde3d4433aff943)，并安装 OpenCV。使用 CoTracker3 官方 `scaled_offline.pth` 与 SAM 2.1 `sam2.1_hiera_large.pt`。通过上游安装或 `PYTHONPATH` 让 `--tracker-python` 指向的解释器能导入 `cotracker` 和 `sam2`。
- 透明腕部参考和固定 Ego 局部补全使用 [ProPainter](https://github.com/sczhou/ProPainter/tree/326782529a63d997cab80ab21439b92ed422b3d3)。按上游说明下载权重，将上游额外依赖装入运行主脚本的 CUDA 环境。主脚本使用同一解释器启动 ProPainter。各模型代码与权重适用各自上游的许可。
- `--atlas` 指定按视角命名的参考纹理目录，文件名为 `ego.npz`、`left_wrist.npz` 和 `right_wrist.npz`，可按需提供。固定 Ego 参考的拍摄位置需与待处理录像对齐。始终未被拍到的贴纸下方纹理只能根据可见参考和邻近材质估计。

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python aruco-restoration/video/surface_loop/run_group.py \
  /path/to/inputs ./work ./outputs \
  --profile /path/to/scene.json \
  --atlas /path/to/atlas \
  --propainter /path/to/ProPainter \
  --tracker-python /path/to/tracking-env/bin/python \
  --points /path/to/scaled_offline.pth \
  --sam /path/to/sam2.1_hiera_large.pt
```

### 制作固定机位参考

使用下列命令将参考图和区域标注打包。图像路径相对于清单，所有坐标使用参考图的像素坐标。`image` 是带纸原图，`clean` 是同尺寸、已对齐的干净参考，`polygons` 覆盖整张纸。对于带码贴纸，`anchor` 填对应 ArUco 检测返回的四个有序角点。无编码白纸也可在清单中用独立多边形标注并省略 `anchor` 和 `id`。`group` 对应场景配置的 `ego_group`。可用 `register_image` 和 `register` 提供同机位的稳定矩形区域 `[left, top, right, bottom]` 来进行配准。

```bash
.venv/bin/python aruco-restoration/video/pack_texture_atlas.py \
  /path/to/manifest.json /path/to/atlas/ego.npz
```

```json
{
  "register_image": "reference.png",
  "register": [[30, 40, 130, 180]],
  "items": [{
    "image": "reference.png",
    "clean": "clean.png",
    "material": "clear",
    "group": "B",
    "id": 2,
    "anchor": [[210, 170], [249, 170], [249, 209], [210, 209]],
    "polygons": [[[204, 164], [255, 164], [255, 215], [204, 215]]]
  }]
}
```

## 测试

```bash
.venv/bin/python -m unittest discover -s aruco-restoration/video -p 'test_*.py'
```
