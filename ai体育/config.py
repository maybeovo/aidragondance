#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置文件 - 可调整的参数设置
"""

# 颜色特征点设置
TARGET_COLORS = [
    (0, 0, 255),    # 红色 (BGR格式)
    (0, 255, 0),    # 绿色
    (255, 0, 0)     # 蓝色
]

# 检测参数
DETECTION_PARAMS = {
    'color_tolerance': 30,      # 颜色容差
    'min_area': 50,            # 最小区域面积
    'max_area': 5000,          # 最大区域面积
    'morphology_kernel_size': 5,  # 形态学操作核大小
}

# 追踪参数
TRACKING_PARAMS = {
    'max_distance': 100,        # 最大追踪距离
    'min_trajectory_length': 5,  # 最小轨迹长度
}

# 可视化参数
VISUALIZATION_PARAMS = {
    'trajectory_thickness': 3,   # 轨迹线粗细
    'point_radius': 8,          # 特征点半径
    'point_thickness': 2,       # 特征点边框粗细
    'text_size': 0.7,           # 文本大小
    'text_thickness': 2,        # 文本粗细
}

# 视频处理参数
VIDEO_PARAMS = {
    'output_fps': 30,           # 输出视频帧率
    'output_codec': 'mp4v',     # 输出视频编码
    'preview_scale': 1.0,       # 预览窗口缩放
}

# 文件路径设置
PATHS = {
    'output_dir': 'output',     # 输出目录
    'temp_dir': 'temp',        # 临时文件目录
}

# 调试设置
DEBUG = {
    'show_detection_mask': False,  # 显示检测掩码
    'save_debug_frames': False,    # 保存调试帧
    'verbose_logging': True,      # 详细日志
}
