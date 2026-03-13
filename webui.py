import os
import sys
import tempfile
import zipfile
from functools import lru_cache
from typing import Optional, Tuple

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import cv2
import gradio as gr
import numpy as np
import torch
from torchvision.transforms.functional import normalize

from basicsr.archs.rrdbnet_arch import RRDBNet
from basicsr.utils import img2tensor, tensor2img
from basicsr.utils.download_util import load_file_from_url
from basicsr.utils.misc import get_device
from basicsr.utils.realesrgan_utils import RealESRGANer
from basicsr.utils.registry import ARCH_REGISTRY
from facelib.utils.face_restoration_helper import FaceRestoreHelper
from facelib.utils.misc import is_gray

PRETRAIN_MODEL_URL = {
    "codeformer": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
    "realesrgan_x2plus": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/RealESRGAN_x2plus.pth",
}


DEVICE = get_device()


def _ensure_uint8_rgb(img: np.ndarray) -> np.ndarray:
    if img is None:
        return img
    if img.dtype == np.uint8:
        return img
    img_f = img.astype(np.float32, copy=False)
    max_v = float(np.max(img_f)) if img_f.size else 0.0
    if max_v <= 1.0:
        img_f = img_f * 255.0
    img_f = np.clip(img_f, 0.0, 255.0)
    return img_f.astype(np.uint8)


def _zip_restored_faces(restored_faces_bgr: list[np.ndarray]) -> Optional[str]:
    if len(restored_faces_bgr) == 0:
        return None
    fd, zip_path = tempfile.mkstemp(suffix=".zip", prefix="codeformer_faces_", dir=None)
    os.close(fd)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, face_bgr in enumerate(restored_faces_bgr):
            ok, buf = cv2.imencode(".png", face_bgr)
            if not ok:
                continue
            zf.writestr(f"face_{idx:02d}.png", buf.tobytes())
    return zip_path


@lru_cache(maxsize=1)
def get_codeformer_net() -> torch.nn.Module:
    net = ARCH_REGISTRY.get("CodeFormer")(
        dim_embd=512,
        codebook_size=1024,
        n_head=8,
        n_layers=9,
        connect_list=["32", "64", "128", "256"],
    ).to(DEVICE)
    ckpt_path = load_file_from_url(
        url=PRETRAIN_MODEL_URL["codeformer"],
        model_dir=os.path.join(ROOT_DIR, "weights", "CodeFormer"),
        progress=True,
        file_name=None,
    )
    checkpoint = torch.load(ckpt_path, map_location="cpu")["params_ema"]
    net.load_state_dict(checkpoint, strict=True)
    net.eval()
    return net


@lru_cache(maxsize=8)
def get_realesrgan_upsampler(tile: int) -> RealESRGANer:
    use_half = False
    if torch.cuda.is_available():
        no_half_gpu_list = ["1650", "1660"]
        if not True in [
            gpu in torch.cuda.get_device_name(0) for gpu in no_half_gpu_list
        ]:
            use_half = True
    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=2,
    )
    model_path = load_file_from_url(
        url=PRETRAIN_MODEL_URL["realesrgan_x2plus"],
        model_dir=os.path.join(ROOT_DIR, "weights", "realesrgan"),
        progress=True,
        file_name=None,
    )
    return RealESRGANer(
        scale=2,
        model_path=model_path,
        model=model,
        tile=int(tile),
        tile_pad=40,
        pre_pad=0,
        half=use_half,
    )


def _safe_limits(
    img: np.ndarray,
    upscale: int,
    background_enhance: bool,
    face_upsample: bool,
) -> Tuple[int, bool, bool]:
    upscale = int(upscale)
    if upscale > 4:
        upscale = 4
    if upscale > 2 and max(img.shape[:2]) > 1000:
        upscale = 2
    if max(img.shape[:2]) > 1500:
        upscale = 1
        background_enhance = False
        face_upsample = False
    return upscale, background_enhance, face_upsample


def restore_one(
    image: np.ndarray,
    background_enhance: bool,
    face_upsample: bool,
    upscale: int,
    codeformer_fidelity: float,
    detection_model: str,
    only_center_face: bool,
    output_face_only: bool,
    draw_box: bool,
    has_aligned: bool,
    bg_tile: int,
) -> Tuple[Optional[np.ndarray], Optional[str], Optional[list[np.ndarray]], Optional[str]]:
    if image is None:
        return None, None, None, None

    codeformer_net = get_codeformer_net()
    img_rgb_u8 = _ensure_uint8_rgb(image)
    img_bgr = cv2.cvtColor(img_rgb_u8, cv2.COLOR_RGB2BGR)

    upscale, background_enhance, face_upsample = _safe_limits(
        img_bgr, upscale, background_enhance, face_upsample
    )

    bg_upsampler = get_realesrgan_upsampler(bg_tile) if background_enhance else None
    face_upsampler = get_realesrgan_upsampler(bg_tile) if face_upsample else None

    face_helper = FaceRestoreHelper(
        upscale,
        face_size=512,
        crop_ratio=(1, 1),
        det_model=detection_model,
        save_ext="png",
        use_parse=True,
        device=DEVICE,
    )
    face_helper.clean_all()

    if has_aligned:
        img_bgr = cv2.resize(img_bgr, (512, 512), interpolation=cv2.INTER_LINEAR)
        face_helper.is_gray = is_gray(img_bgr, threshold=5)
        face_helper.cropped_faces = [img_bgr]
    else:
        face_helper.read_image(img_bgr)
        num_det_faces = face_helper.get_face_landmarks_5(
            only_keep_largest=bool(output_face_only),
            only_center_face=only_center_face if not output_face_only else False,
            resize=640,
            eye_dist_threshold=5,
        )
        if num_det_faces == 0:
            raise gr.Error("未检测到人脸：请换一张更清晰/更大的人脸图片，或切换检测模型。")
        face_helper.align_warp_face()

    for cropped_face in face_helper.cropped_faces:
        cropped_face_t = img2tensor(cropped_face / 255.0, bgr2rgb=True, float32=True)
        normalize(
            cropped_face_t, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), inplace=True
        )
        cropped_face_t = cropped_face_t.unsqueeze(0).to(DEVICE)

        try:
            with torch.no_grad():
                output = codeformer_net(cropped_face_t, w=codeformer_fidelity, adain=True)[
                    0
                ]
                restored_face = tensor2img(output, rgb2bgr=True, min_max=(-1, 1))
            del output
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            restored_face = tensor2img(cropped_face_t, rgb2bgr=True, min_max=(-1, 1))

        restored_face = restored_face.astype("uint8")
        face_helper.add_restored_face(restored_face)

    restored_img = None
    if not has_aligned and output_face_only:
        restored_img = (
            face_helper.restored_faces[0] if face_helper.restored_faces else img_bgr
        )
    elif not has_aligned:
        if bg_upsampler is not None:
            bg_img = bg_upsampler.enhance(img_bgr, outscale=upscale)[0]
        else:
            bg_img = None
        face_helper.get_inverse_affine(None)
        if face_upsample and face_upsampler is not None:
            restored_img = face_helper.paste_faces_to_input_image(
                upsample_img=bg_img, draw_box=draw_box, face_upsampler=face_upsampler
            )
        else:
            restored_img = face_helper.paste_faces_to_input_image(
                upsample_img=bg_img, draw_box=draw_box
            )
    else:
        restored_img = face_helper.restored_faces[0] if face_helper.restored_faces else img_bgr

    out_rgb = cv2.cvtColor(restored_img, cv2.COLOR_BGR2RGB)

    fd, out_path = tempfile.mkstemp(suffix=".png", prefix="codeformer_", dir=None)
    os.close(fd)
    cv2.imwrite(out_path, restored_img)

    restored_faces_rgb = [
        cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB) for face_bgr in face_helper.restored_faces
    ]
    faces_zip_path = _zip_restored_faces(face_helper.restored_faces)
    return out_rgb, out_path, restored_faces_rgb, faces_zip_path


def build_demo() -> gr.Blocks:
    examples = [
        [
            os.path.join(ROOT_DIR, "inputs", "whole_imgs", "00.jpg"),
            True,
            True,
            2,
            0.5,
            "retinaface_resnet50",
            False,
            False,
            False,
            False,
            400,
        ],
        [
            os.path.join(ROOT_DIR, "inputs", "whole_imgs", "06.png"),
            True,
            True,
            2,
            0.7,
            "retinaface_resnet50",
            False,
            False,
            False,
            False,
            400,
        ],
    ]

    with gr.Blocks(title="CodeFormer WebUI") as demo:
        gr.Markdown("## CodeFormer WebUI")

        with gr.Row():
            inp = gr.Image(label="输入图片", type="numpy")
            out = gr.Image(label="输出图片", type="numpy")

        with gr.Accordion("参数", open=True):
            with gr.Row():
                background_enhance = gr.Checkbox(
                    value=True, label="背景增强 (RealESRGAN)"
                )
                face_upsample = gr.Checkbox(value=True, label="人脸二次放大 (RealESRGAN)")
                draw_box = gr.Checkbox(value=False, label="画人脸框")
            with gr.Row():
                upscale = gr.Slider(
                    1, 4, value=2, step=1, label="放大倍数 (1-4)"
                )
                fidelity = gr.Slider(
                    0,
                    1,
                    value=0.5,
                    step=0.01,
                    label="CodeFormer Fidelity (0 更偏质量, 1 更偏身份一致)",
                )
            with gr.Row():
                detection_model = gr.Dropdown(
                    choices=[
                        "retinaface_resnet50",
                        "retinaface_mobile0.25",
                        "YOLOv5l",
                        "YOLOv5n",
                        "dlib",
                    ],
                    value="retinaface_resnet50",
                    label="人脸检测模型",
                )
                only_center_face = gr.Checkbox(value=False, label="仅处理中心人脸")
                output_face_only = gr.Checkbox(
                    value=False, label="仅输出裁剪人脸(最大)"
                )
                has_aligned = gr.Checkbox(
                    value=False, label="输入已对齐裁剪 (512x512)"
                )
            bg_tile = gr.Slider(
                0,
                800,
                value=400,
                step=10,
                label="RealESRGAN tile (0 表示不分块，显存占用更高)",
            )

        run_btn = gr.Button("开始修复")
        file_out = gr.File(label="下载输出文件")
        faces_gallery = gr.Gallery(label="修复人脸列表", columns=4)
        faces_zip = gr.File(label="下载所有修复人脸 (zip)")

        run_btn.click(
            fn=restore_one,
            inputs=[
                inp,
                background_enhance,
                face_upsample,
                upscale,
                fidelity,
                detection_model,
                only_center_face,
                output_face_only,
                draw_box,
                has_aligned,
                bg_tile,
            ],
            outputs=[out, file_out, faces_gallery, faces_zip],
        )

        gr.Examples(
            examples=examples,
            inputs=[
                inp,
                background_enhance,
                face_upsample,
                upscale,
                fidelity,
                detection_model,
                only_center_face,
                output_face_only,
                draw_box,
                has_aligned,
                bg_tile,
            ],
        )

    return demo


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    demo = build_demo()
    demo.queue()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)
