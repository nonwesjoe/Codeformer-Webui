# CodeFormer WebUI（本地版）

这个仓库在原始 CodeFormer 的基础上，增加了一个本地 WebUI（Gradio），用于对整图自动检测人脸、裁剪对齐、修复并回贴，同时支持导出所有修复后的人脸。

核心入口：`webui.py`

## 功能

- 输入整图，自动检测人脸并裁剪对齐（无需提前跑 `scripts/crop_align_face.py`）
- 多人脸场景：逐张人脸修复后再贴回原图
- 可选背景增强 / 人脸二次放大（RealESRGAN）
- 输出：
  - 最终图像预览与下载
  - 所有检测到的修复人脸（Gallery 展示 + zip 下载）
- 支持“仅输出裁剪人脸(最大)”模式（只导出最大人脸，不回贴整图）

## 环境与安装

建议 Python 3.8+。

1) 安装依赖（含 Gradio）：

```bash
cd CodeFormer
pip install -r requirements.txt
```

2) 安装 BasicSR 相关（开发模式）：

```bash
python basicsr/setup.py develop
```

说明：
- 需要你按本机 CUDA/CPU 环境安装对应版本的 `torch/torchvision`（如果你已经能运行原始 `inference_codeformer.py`，通常这里就没问题）。
- `dlib` 只有在你选择“dlib 作为检测模型”时才需要；默认的 retinaface 不强依赖 dlib。

## 启动 WebUI

```bash
python webui.py --host 0.0.0.0 --port 7860
```

可选参数：
- `--share`：开启 Gradio 的分享链接（需要外网可用）

浏览器打开提示的地址即可。

## 使用说明

1) 上传“原图”
2) 根据需求调整参数（见下）
3) 点击“开始修复”

页面会返回：
- 输出图片（预览）
- 输出图片文件（可下载 png）
- 修复人脸列表（Gallery）
- 下载所有修复人脸（zip）

## 参数说明（WebUI）

- 背景增强 (RealESRGAN)：对非人脸区域做 2x 超分增强
- 人脸二次放大 (RealESRGAN)：对修复后的人脸区域再做超分
- 放大倍数 (1-4)：整图最终放大倍数（过大或输入分辨率过高时会自动降档，避免显存爆）
- CodeFormer Fidelity：
  - 0 更偏质量（更“修复”）
  - 1 更偏身份一致（更“保真”）
- 人脸检测模型：retinaface / YOLO / dlib（不同模型速度与准确率不同）
- 仅处理中心人脸：只处理画面中心附近的人脸
- 仅输出裁剪人脸(最大)：只输出最大人脸的修复结果（不回贴整图）
- 输入已对齐裁剪 (512x512)：你的输入已经是 512x512 对齐人脸时勾选
- RealESRGAN tile：分块推理，降低显存占用（0 为不分块，显存占用更高）

## 权重下载位置

首次运行 WebUI 会自动下载权重到：
- `weights/CodeFormer/`（CodeFormer）
- `weights/realesrgan/`（RealESRGAN）
- `weights/facelib/`（检测/解析相关，按需下载）

## 常见问题

- 启动时报 `ModuleNotFoundError: No module named 'torch'`
  - 说明当前 Python 环境未安装 torch，请先安装与本机 CUDA/CPU 匹配的 torch/torchvision。
- 检测不到人脸
  - 换更清晰/更大的正脸图，或切换检测模型（例如 retinaface_resnet50 / dlib）。
- 速度慢
  - CPU 推理会很慢；建议使用 CUDA；或关闭背景增强/人脸二次放大。

## 鸣谢 / 引用 / 许可

本 WebUI 基于 CodeFormer 原项目推理流程封装而来：
- 论文：https://arxiv.org/abs/2206.11253
- 原项目：https://github.com/sczhou/CodeFormer

许可协议以原仓库 [LICENSE](LICENSE) 为准（NTU S-Lab License 1.0）。

---
### Acknowledgement

This project is based on [BasicSR](https://github.com/XPixelGroup/BasicSR). Some codes are brought from [Unleashing Transformers](https://github.com/samb-t/unleashing-transformers), [YOLOv5-face](https://github.com/deepcam-cn/yolov5-face), and [FaceXLib](https://github.com/xinntao/facexlib). We also adopt [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) to support background image enhancement. Thanks for their awesome works.

### Citation
If our work is useful for your research, please consider citing:

    @inproceedings{zhou2022codeformer,
        author = {Zhou, Shangchen and Chan, Kelvin C.K. and Li, Chongyi and Loy, Chen Change},
        title = {Towards Robust Blind Face Restoration with Codebook Lookup TransFormer},
        booktitle = {NeurIPS},
        year = {2022}
    }


### Contact
If you have any questions, please feel free to reach me out at `shangchenzhou@gmail.com`. 
