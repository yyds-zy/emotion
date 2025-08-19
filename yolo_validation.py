import os
import cv2
import pandas as pd
import torch
import sys
# 集成情感识别模型
from emotion_recognition_pipeline_tmp import predict_single_clip_yolo, load_prediction_model, load_feature_extractor

sub_module_path = os.path.abspath(os.path.join(os.path.dirname(__file__), './detection/det/'))
sys.path.append(sub_module_path)
from ultralytics import YOLO

EMOTION_CLASS_MODEL_PATH = r"D:/emotion_model/AV_Base_v3/2025-07-22-14-04-04/best.pth"
CLIP_MODEL = "clip-vit-large-patch14"
YOLO_MODEL_PATH = 'weights/detector/model_11n.pt'

def crop_face_yolo(frame, results):
    """根据YOLO检测结果裁剪人脸区域并返回224x224图片"""
    boxes = results[0].boxes.xyxy.cpu().numpy() if hasattr(results[0].boxes, 'xyxy') else []
    if len(boxes) == 0:
        return None
    x1, y1, x2, y2 = boxes[0].astype(int)
    face_img = frame[y1:y2, x1:x2]
    if face_img.size == 0:
        return None
    face_img = cv2.resize(face_img, (224, 224))
    return face_img

# 将MP4视频按指定fps抽帧并检测人脸
def extract_faces_from_video(video_path, detector, fps=30):
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(int(video_fps // fps), 1)
    idx = 0
    faces = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % frame_interval == 0:
            results = detector.predict(frame, verbose=False)
            face_img = crop_face_yolo(frame, results)
            if face_img is not None:
                faces.append(face_img)
        idx += 1
    cap.release()
    return faces

def main():
    csv_path = "seed0_MER25_AVU_valid_tmp.csv"
    video_dir = "dataset_mp4_tmp"
    output_csv = "seed0_MER25_AVU_valid_with_result_mp4_tmp.csv"

    # 加载模型
    emotion_model = load_prediction_model(EMOTION_CLASS_MODEL_PATH, gpu=0)
    feat_model, processor = load_feature_extractor(CLIP_MODEL)
    detector = YOLO(YOLO_MODEL_PATH)

    df = pd.read_csv(csv_path)
    results = []
    total = len(df)
    for idx, row in df.iterrows():
        name = row['name']
        video_path = os.path.join(video_dir, f"{name}.mp4")
        if not os.path.exists(video_path):
            print(f"[{idx+1}/{total}] {video_path} 不存在，跳过")
            results.append("not_found")
            continue
        faces = extract_faces_from_video(video_path, detector, fps=30)
        if not faces:
            print(f"[{idx+1}/{total}] {name}: 未检测到人脸")
            results.append("no_face")
            continue
        try:
            # 假设模型支持传入人脸帧列表
            pred = predict_single_clip_yolo(
                faces=faces,  # 你的模型需支持frames参数
                model_path=None,
                model=emotion_model,
                feat_model=feat_model,
                processor=processor,
                gpu=0,
            )
            results.append(pred['预测情感'])
            print(f"[{idx+1}/{total}] {name}: {pred['预测情感']}")
        except Exception as e:
            print(f"[{idx+1}/{total}] {name}: 预测失败 {e}")
            results.append("error")
        finally:
            # 显式释放变量和显存
            del faces
            del pred
            torch.cuda.empty_cache()
    df['result'] = results
    df.to_csv(output_csv, index=False)
    print(f"已保存到 {output_csv}")


# -------------------------------------------------
# 调用示例（把下面几行放到脚本最底部，或直接命令行调用）
# -------------------------------------------------
if __name__ == "__main__":
    # 方式一：保持原批量处理入口
    main()

    # 方式二：仅分析单个视频
    # single_video_path = r"D:/workspace/emo_demo_v1/VIDEO_MP4/video_2025_08_11_15_49_52.mp4"  # 换成你的路径
    # analyze_single_video(single_video_path)