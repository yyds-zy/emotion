import argparse
import os
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoModel, AutoFeatureExtractor
import os.path as osp
from models import get_models  

# 模型和特征提取相关配置
CLIP_MODEL = "clip-vit-large-patch14"
EMOTIONS = ["neutral", "angry", "happy", "sad", "worried", "surprise"]  # 情感标签

def load_feature_extractor(model_name):
    """加载预训练特征提取模型"""
    if model_name == CLIP_MODEL:
        model_dir = r"D:/emotion_model/clip-vit-large-patch14"  # 替换为实际路径
        model = AutoModel.from_pretrained(model_dir)
        model.cuda()
        feature_extractor = AutoFeatureExtractor.from_pretrained(model_dir)
        return model, feature_extractor
    

def extract_visual_features(clip_path, model, feature_extractor):
    """从clip0.npy提取视觉特征"""
    # 读取帧数据（假设格式为 [帧数, H, W, 3] BGR）
    frames = np.load(clip_path)
    if len(frames.shape) != 4:
        raise ValueError(f"clip0.npy格式错误，需为[帧数, H, W, 3]，实际为{frames.shape}")
    T, H, W, C = frames.shape
    print(f"帧数={T}, 高={H}, 宽={W}")    
    
    # 转换为RGB并预处理
    images = [Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) for frame in frames]
    inputs = feature_extractor(images=images, return_tensors="pt")["pixel_values"].cuda()
    
    # 提取特征并聚合
    with torch.no_grad():
        frame_features = model.get_image_features(inputs)  # [帧数, 768]
    utterance_feature = torch.mean(frame_features, dim=0).unsqueeze(0)  # [1, 768]
    return utterance_feature


def load_prediction_model(model_path, gpu=0):
    """加载训练好的分类模型"""
    torch.cuda.set_device(gpu)
    
    args_dir = osp.dirname(model_path)
    load_args_path = osp.join(args_dir, "best_args.npy")
    load_args = np.load(load_args_path, allow_pickle=True).item()["args"]
    args = load_args

    model = get_models(args).cuda()
    # 加载权重
    model.load_state_dict(
        torch.load(model_path, map_location=f"cuda:{gpu}", weights_only=True)
        )
    
    print("load model: {} \n".format(args.model))
    print("load model weight: {} \n".format(model_path))
    model.eval()
    return model


# predict_single_clip 支持传入已加载的 feat_model、processor、model
def predict_single_clip(
    clip_path,
    model_path=None,
    model=None,
    feature_model=CLIP_MODEL,
    feat_model=None,
    processor=None,
    gpu=0
):
    """完整流程：提取特征 -> 模型预测 -> 返回分类结果"""
    # 1. 提取视觉特征
    if feat_model is None or processor is None:
        feat_model, processor = load_feature_extractor(feature_model)
    visual_feat = extract_visual_features(clip_path, feat_model, processor)
    audio_feat = visual_feat

    # 2. 加载分类模型（优先用已加载模型对象）
    if model is None:
        if model_path is None:
            raise ValueError("model和model_path不能同时为None")
        model = load_prediction_model(model_path, gpu)

    batch = {}
    batch["videos"] = visual_feat.float().cuda()
    batch["audios"] = audio_feat.float().cuda()

    with torch.no_grad():
        _, emos_out, _, _ = model(batch)

    prob = torch.softmax(emos_out, dim=1).cpu().numpy()[0]
    pred_idx = np.argmax(prob)
    pred_label = EMOTIONS[pred_idx]

    return {
        "预测情感": pred_label,
        "情感概率": {EMOTIONS[i]: float(prob[i]) for i in range(len(EMOTIONS))},
        "置信度": float(prob[pred_idx])
    }


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--clip_path", default="/mnt/public/yc/emo_demo_v1/data/clip_0.npy", help="输入的clip0.npy路径")
#     parser.add_argument("--model_path", default="/mnt/public/yc/EmoNet_2B/saved/seed1_MER25_V/AV_Base_v3/2025-07-22-14-04-04/best.pth", help="训练好的模型权重路径（如best.pth）")
#     parser.add_argument("--gpu", type=int, default=0, help="使用的GPU编号")
#     args = parser.parse_args()
    
#     # 执行预测
#     result = predict_single_clip(
#         clip_path=args.clip_path,
#         model_path=args.model_path,
#         gpu=args.gpu
#     )
    
#     # 输出结果
#     print("\n===== 预测结果 =====")
#     print(f"预测情感标签: {result['预测情感']}")
#     print("各情感概率:")
#     for emo, p in result["情感概率"].items():
#         print(f"  {emo}: {p:.4f}")
#     print(f"置信度: {result['置信度']:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip_path", default="dataset_npy", help="输入的npy文件目录")
    parser.add_argument("--csv_path", default="seed0_MER25_AVU_valid.csv", help="csv文件路径")
    parser.add_argument("--output_csv", default="seed0_MER25_AVU_valid_with_result.csv", help="输出csv路径")
    parser.add_argument("--model_path", default="D:/emotion_model/AV_Base_v3/2025-07-22-14-04-04/best.pth", help="训练好的模型权重路径（如best.pth）")
    parser.add_argument("--gpu", type=int, default=0, help="使用的GPU编号")
    args = parser.parse_args()

    # 只加载一次特征提取模型和分类模型
    print("加载特征提取模型...")
    feat_model, processor = load_feature_extractor(CLIP_MODEL)
    print("加载分类模型...")
    pred_model = load_prediction_model(args.model_path, args.gpu)

    result_dict = {}
    npy_files = [fname for fname in os.listdir(args.clip_path) if fname.endswith('.npy')]
    total = len(npy_files)
    for idx, fname in enumerate(npy_files, 1):
        fpath = os.path.join(args.clip_path, fname)
        try:
            # 只传递已加载的模型对象
            pred = predict_single_clip(
                fpath,
                model_path=None,
                feature_model=CLIP_MODEL,
                gpu=args.gpu,
                feat_model=feat_model,
                processor=processor,
                model=pred_model
            )
            result_dict[os.path.splitext(fname)[0]] = pred['预测情感']
            print(f"[{idx}/{total}] {fname}: {pred['预测情感']}")
        except Exception as e:
            print(f"[{idx}/{total}] {fname}: 预测失败 {e}")
            result_dict[os.path.splitext(fname)[0]] = "error"
        finally:
            # 显式释放变量和显存
            del pred
            torch.cuda.empty_cache()
    df = pd.read_csv(args.csv_path)
    df['result'] = df['name'].map(result_dict)
    df.to_csv(args.output_csv, index=False)
    print(f"已保存到 {args.output_csv}")

if __name__ == "__main__":
    main()