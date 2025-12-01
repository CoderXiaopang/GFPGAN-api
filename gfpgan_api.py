import os
import io
import base64
import cv2
import numpy as np
import torch
import uvicorn
import logging
from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from typing import Optional
import requests
from basicsr.utils import imwrite
from gfpgan import GFPGANer

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 创建 FastAPI 应用
app = FastAPI(title="GFPGAN API", description="基于 GFPGAN 的人脸修复 API")

# 模型配置类
class ModelConfig:
    def __init__(self):
        self.restorer = None
        self.bg_upsampler = None
        self.version = "RestoreFormer"
        self.upscale = 2
        self.weight = 0.5

# 初始化模型配置
model_config = ModelConfig()

# 请求模型
class ImageRequest(BaseModel):
    image_base64: str = None
    image_url: str = None
    version: str = "RestoreFormer"
    upscale: int = 2
    aligned: bool = False
    only_center_face: bool = False
    weight: float = 0.5

# 加载模型 - 使用同步方式，与官方实现保持一致
@app.on_event("startup")
def load_model():
    global model_config

    logger.info("开始加载模型...")

    # 检查 CUDA 可用性
    cuda_available = torch.cuda.is_available()
    logger.info(f"CUDA 可用性: {cuda_available}")

    # ------------------------ 设置背景上采样器 ------------------------
    if model_config.bg_upsampler is None:
        try:
            # 参照官方实现，设置背景上采样器
            if cuda_available:
                try:
                    from basicsr.archs.rrdbnet_arch import RRDBNet
                    from realesrgan import RealESRGANer
                    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=2)
                    model_config.bg_upsampler = RealESRGANer(
                            scale=2,
                            model_path='https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth',
                            model=model,
                            tile=2000,  # 用户要求的tile值
                            tile_pad=10,
                            pre_pad=0,
                            half=True)
                    logger.info("背景上采样器已加载")
                except ImportError:
                    logger.warning("realesrgan 未安装，将不使用背景上采样器")
                    model_config.bg_upsampler = None
            else:
                logger.info("未使用 CUDA，将不使用背景上采样器")
                model_config.bg_upsampler = None
        except Exception as e:
            logger.error(f"加载背景上采样器时出错: {str(e)}")
            model_config.bg_upsampler = None

    # ------------------------ 设置 GFPGAN 模型 ------------------------
    try:
        # 参照官方实现直接初始化模型
        update_model(model_config.version)
        logger.info("模型初始化完成")
    except Exception as e:
        logger.error(f"初始化 GFPGAN 模型时出错: {str(e)}")
        # 尝试使用默认参数重新初始化
        try:
            logger.info("尝试使用默认参数重新初始化模型")
            # 使用固定的默认配置 - 改为RestoreFormer
            arch = 'RestoreFormer'
            channel_multiplier = 2
            model_name = 'RestoreFormer'
            url = 'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/RestoreFormer.pth'

            # 确定模型路径
            model_path = os.path.join('experiments/pretrained_models', model_name + '.pth')
            if not os.path.isfile(model_path):
                model_path = os.path.join('gfpgan/weights', model_name + '.pth')
            if not os.path.isfile(model_path):
                model_path = url

            # 直接初始化模型
            model_config.restorer = GFPGANer(
                model_path=model_path,
                upscale=model_config.upscale,
                arch=arch,
                channel_multiplier=channel_multiplier,
                bg_upsampler=model_config.bg_upsampler)

            model_config.version = model_name.split('v')[1]
            logger.info(f"使用默认配置成功初始化模型: {model_config.version}")
        except Exception as inner_e:
            logger.critical(f"无法初始化模型: {str(inner_e)}")
            # 在启动失败时设置restorer为None，让健康检查能正确反映状态
            model_config.restorer = None

# 更新模型 - 使用同步方式，与官方inference_gfpgan.py保持一致
def update_model(version):
    global model_config

    logger.info(f"更新模型版本: {version}")

    # 检查版本参数
    if not version or version not in ['1', '1.2', '1.3', '1.4', 'RestoreFormer']:
        logger.warning(f"无效的版本号: {version}，将使用默认版本 RestoreFormer")
        version = 'RestoreFormer'

    # 参照官方实现，设置模型配置
    if version == '1':
        arch = 'original'
        channel_multiplier = 1
        model_name = 'GFPGANv1'
        url = 'https://github.com/TencentARC/GFPGAN/releases/download/v0.1.0/GFPGANv1.pth'
    elif version == '1.2':
        arch = 'clean'
        channel_multiplier = 2
        model_name = 'GFPGANCleanv1-NoCE-C2'
        url = 'https://github.com/TencentARC/GFPGAN/releases/download/v0.2.0/GFPGANCleanv1-NoCE-C2.pth'
    elif version == '1.3':
        arch = 'clean'
        channel_multiplier = 2
        model_name = 'GFPGANv1.3'
        url = 'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth'
    elif version == '1.4':
        arch = 'clean'
        channel_multiplier = 2
        model_name = 'GFPGANv1.4'
        url = 'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth'
    elif version == 'RestoreFormer':
        arch = 'RestoreFormer'
        channel_multiplier = 2
        model_name = 'RestoreFormer'
        url = 'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/RestoreFormer.pth'

    # 确定模型路径 - 参照官方实现的路径搜索逻辑
    logger.info(f"查找模型文件: {model_name}")
    model_path = os.path.join('experiments/pretrained_models', model_name + '.pth')
    logger.info(f"检查路径1: {model_path}")
    if not os.path.isfile(model_path):
        model_path = os.path.join('gfpgan/weights', model_name + '.pth')
        logger.info(f"检查路径2: {model_path}")
    if not os.path.isfile(model_path):
        model_path = url
        logger.info(f"使用下载链接: {model_path}")

    # 初始化 GFPGAN 恢复器 - 与官方实现保持一致
    logger.info(f"初始化 GFPGANer: 版本={version}, 架构={arch}, 通道乘数={channel_multiplier}, 上采样={model_config.upscale}")
    from gfpgan import GFPGANer

    # 确保使用正确的参数
    model_config.restorer = GFPGANer(
        model_path=model_path,
        upscale=model_config.upscale,
        arch=arch,
        channel_multiplier=channel_multiplier,
        bg_upsampler=model_config.bg_upsampler
    )

    model_config.version = version
    logger.info(f"模型更新成功: {version}")

# 从 base64 字符串解码图像
def decode_base64_image(base64_str):
    try:
        # 移除前缀（如果有）
        if base64_str.startswith('data:image'):
            base64_str = base64_str.split(',')[1]

        # 解码 base64
        img_data = base64.b64decode(base64_str)

        # 转换为 numpy 数组
        img = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError("无法解码图像")

        return img
    except Exception as e:
        raise ValueError(f"base64 解码失败: {str(e)}")

# 从 URL 加载图像
def load_image_from_url(url):
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        img = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError("无法从 URL 加载图像")

        return img
    except Exception as e:
        raise ValueError(f"URL 图像加载失败: {str(e)}")

# 将图像编码为 base64
def encode_image_to_base64(img):
    _, buffer = cv2.imencode('.png', img)
    return base64.b64encode(buffer).decode('utf-8')

# API 根路径
@app.get("/")
async def root():
    return {"message": "GFPGAN API 服务正在运行"}

# 健康检查
@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_version": model_config.version}

# 增强图像 - 使用同步方式，与官方实现保持一致
@app.post("/enhance")
def enhance_image(request: ImageRequest):
    logger.info("收到增强请求")

    # 检查模型是否已初始化
    if model_config.restorer is None:
        logger.warning("模型尚未初始化")
        raise HTTPException(status_code=503, detail="模型尚未初始化，请稍后再试")

    try:
        # 检查输入
        if not request.image_base64 and not request.image_url:
            raise HTTPException(status_code=400, detail="必须提供 image_base64 或 image_url")

        # 加载图像
        logger.info("解析输入图像")
        if request.image_base64:
            img = decode_base64_image(request.image_base64)
        else:
            img = load_image_from_url(request.image_url)

        # 如果模型版本变化，更新模型
        if request.version != model_config.version:
            logger.info(f"更新模型版本: {model_config.version} -> {request.version}")
            update_model(request.version)  # 同步调用

        # 增强图像
        logger.info(f"使用模型进行增强: 版本={model_config.version}")
        try:
            # 调用模型的enhance方法，使用官方推荐的参数
            cropped_faces, restored_faces, restored_img = model_config.restorer.enhance(
                img,
                has_aligned=request.aligned or False,  # 默认为False
                only_center_face=request.only_center_face or False,  # 默认为False
                paste_back=True,  # 与官方实现一致
                weight=request.weight if request.weight is not None else 0.5  # 使用默认权重
            )
        except AttributeError as e:
            logger.error(f"增强图像时出现属性错误: {str(e)}")
            if 'NoneType' in str(e) and 'enhance' in str(e):
                logger.critical("restorer对象为None，模型初始化失败")
                raise HTTPException(status_code=500, detail="模型初始化失败，请重启服务")
            raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")

        # 将结果转换为 base64
        restored_img_base64 = encode_image_to_base64(restored_img)
        restored_faces_base64 = [encode_image_to_base64(face) for face in restored_faces]

        # 返回结果
        logger.info("准备响应数据")
        return {
            "restored_image": restored_img_base64,
            "restored_faces": restored_faces_base64,
            "model_version": model_config.version,
            "face_count": len(restored_faces)
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"处理请求时发生未预期错误: {str(e)}")
        raise HTTPException(status_code=500, detail=f"处理失败: {str(e)}")

# 表单方式上传图像
@app.post("/enhance/form")
async def enhance_image_form(
    image_base64: str = Form(None),
    image_url: str = Form(None),
    version: str = Form("RestoreFormer"),
    upscale: int = Form(2),
    aligned: bool = Form(False),
    only_center_face: bool = Form(False),
    weight: float = Form(0.5)
):
    request = ImageRequest(
        image_base64=image_base64,
        image_url=image_url,
        version=version,
        upscale=upscale,
        aligned=aligned,
        only_center_face=only_center_face,
        weight=weight
    )
    return await enhance_image(request)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
