#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
演示程序 - 创建测试视频和运行追踪
"""

import cv2
import numpy as np
import os
from feature_tracker import ColorFeatureTracker

def create_test_video(output_path="test_video.mp4", duration=10, fps=30):
    """
    创建测试视频，包含移动的彩色圆点
    
    Args:
        output_path: 输出视频路径
        duration: 视频时长（秒）
        fps: 帧率
    """
    print(f"创建测试视频: {output_path}")
    
    # 视频参数
    width, height = 800, 600
    total_frames = duration * fps
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # 定义三个移动的彩色圆点
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # 红、绿、蓝
    centers = [(200, 300), (400, 300), (600, 300)]  # 初始位置
    velocities = [(2, 1), (-1, 2), (1, -1)]  # 移动速度
    
    for frame_idx in range(total_frames):
        # 创建黑色背景
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # 更新并绘制三个圆点
        for i, (color, center, velocity) in enumerate(zip(colors, centers, velocities)):
            # 更新位置
            centers[i] = (
                (centers[i][0] + velocity[0]) % width,
                (centers[i][1] + velocity[1]) % height
            )
            
            # 绘制圆点
            cv2.circle(frame, centers[i], 20, color, -1)
            cv2.circle(frame, centers[i], 25, (255, 255, 255), 2)
            
            # 添加标签
            cv2.putText(frame, f"Point {i+1}", 
                       (centers[i][0] - 30, centers[i][1] - 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # 添加帧信息
        cv2.putText(frame, f"Frame: {frame_idx}/{total_frames}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # 写入帧
        out.write(frame)
    
    out.release()
    print(f"测试视频创建完成: {output_path}")

def run_demo():
    """运行演示"""
    print("=== 视频特征点追踪演示 ===")
    
    # 创建测试视频
    test_video = "test_video.mp4"
    if not os.path.exists(test_video):
        create_test_video(test_video)
    
    # 运行追踪
    print("\n开始处理视频...")
    from main import process_video
    process_video(test_video, "output_video.mp4", show_preview=True, save_trajectory=True)
    
    print("\n演示完成!")
    print("生成的文件:")
    print("- test_video.mp4: 原始测试视频")
    print("- output_video.mp4: 带轨迹的输出视频")
    print("- trajectory_test_video.json: 轨迹数据")
    print("- trajectory_plot_test_video.png: 轨迹图")

if __name__ == "__main__":
    run_demo()
