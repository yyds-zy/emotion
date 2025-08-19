import numpy as np
import cv2
import numpy as np
import os
from glob import glob

def get_npy_shape(npy_path):
    """
    查看单个NPY文件的形状及基础信息
    
    参数:
        npy_path: NPY文件的路径
        
    返回:
        包含形状、数据类型等信息的字符串，或错误信息
    """
    try:
        # 加载文件
        data = np.array([npy_path])
        
        # 获取关键信息
        shape = data.shape
        dtype = data.dtype
        ndim = data.ndim  # 维度数量
        size = data.size  # 总元素数量
        
        # 格式化输出
        info = (f"NPY文件信息:\n"
                f"形状: {shape}\n")
        return info
    
    except Exception as e:
        return f"读取文件失败 - {npy_path}\n错误信息: {str(e)}"


# 加载数据
# data = np.load("/mnt/public/yc/emo_demo/data/processed/features/test/openface_face/clip_0/clip_0.npy")
data = np.load("/mnt/public/yc/emo_demo_v1/data/clip_0.npy")
# 指定要保存的帧索引
frame_index = 20  # 第1帧

# 提取帧并保存（OpenCV默认使用BGR格式，需转换为RGB）
frame = data[frame_index]
frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)  # 转换通道顺序
cv2.imwrite(f'/mnt/public/yc/emo_demo_v1/tools/frame_{frame_index+1}.png', frame_bgr)

print(f"已保存第 {frame_index+1} 帧为 frame_{frame_index+1}.png")
print(get_npy_shape(data))
