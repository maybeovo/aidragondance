#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频特征点追踪主程序
用于追踪棍子上的三个颜色鲜明的特征点并提取轨迹
"""

import cv2
import argparse
import os
import sys
from feature_tracker import ColorFeatureTracker

def process_video(input_path, output_path=None, show_preview=True, save_trajectory=True):
    """
    处理视频文件，追踪特征点
    
    Args:
        input_path: 输入视频路径
        output_path: 输出视频路径（可选）
        show_preview: 是否显示预览窗口
        save_trajectory: 是否保存轨迹数据
    """
    # 检查输入文件是否存在
    if not os.path.exists(input_path):
        print(f"错误: 输入文件 '{input_path}' 不存在")
        return
    
    # 初始化追踪器
    tracker = ColorFeatureTracker()
    
    # 打开视频文件
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"错误: 无法打开视频文件 '{input_path}'")
        return
    
    # 获取视频属性
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"视频信息:")
    print(f"  分辨率: {width}x{height}")
    print(f"  帧率: {fps} FPS")
    print(f"  总帧数: {total_frames}")
    
    # 设置输出视频
    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"输出视频将保存到: {output_path}")
    
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 追踪特征点
            features = tracker.track_features(frame)
            
            # 绘制轨迹
            result_frame = tracker.draw_trajectories(frame)
            
            # 添加信息文本
            cv2.putText(result_frame, f"Frame: {frame_count}/{total_frames}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # 显示当前检测到的特征点数量
            for color_idx, points in features.items():
                if points:
                    cv2.putText(result_frame, f"Color {color_idx + 1}: {len(points)} points", 
                               (10, 70 + color_idx * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                               tracker.target_colors[color_idx], 2)
            
            # 保存输出视频
            if out:
                out.write(result_frame)
            
            # 显示预览
            if show_preview:
                cv2.imshow('特征点追踪', result_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("用户中断处理")
                    break
                elif key == ord('s'):
                    # 保存当前帧
                    cv2.imwrite(f'frame_{frame_count}.jpg', result_frame)
                    print(f"已保存帧 {frame_count}")
            
            frame_count += 1
            
            # 显示进度
            if frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"处理进度: {progress:.1f}% ({frame_count}/{total_frames})")
    
    except KeyboardInterrupt:
        print("\n用户中断处理")
    
    finally:
        # 清理资源
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
        
        # 保存轨迹数据
        if save_trajectory:
            trajectory_file = f"trajectory_{os.path.splitext(os.path.basename(input_path))[0]}.json"
            tracker.save_trajectories(trajectory_file)
            print(f"轨迹数据已保存到: {trajectory_file}")
            
            # 生成轨迹图
            plot_file = f"trajectory_plot_{os.path.splitext(os.path.basename(input_path))[0]}.png"
            tracker.plot_trajectories(plot_file)
        
        print("处理完成!")

def process_camera(show_preview=True, save_trajectory=True):
    """
    处理摄像头实时视频
    
    Args:
        show_preview: 是否显示预览窗口
        save_trajectory: 是否保存轨迹数据
    """
    # 初始化追踪器
    tracker = ColorFeatureTracker()
    
    # 打开摄像头
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("错误: 无法打开摄像头")
        return
    
    print("摄像头已启动，按 'q' 退出，按 's' 保存当前帧，按 'r' 重置轨迹")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 追踪特征点
            features = tracker.track_features(frame)
            
            # 绘制轨迹
            result_frame = tracker.draw_trajectories(frame)
            
            # 显示当前检测到的特征点数量
            for color_idx, points in features.items():
                if points:
                    cv2.putText(result_frame, f"Color {color_idx + 1}: {len(points)} points", 
                               (10, 30 + color_idx * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                               tracker.target_colors[color_idx], 2)
            
            # 显示预览
            if show_preview:
                cv2.imshow('实时特征点追踪', result_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):
                    # 保存当前帧
                    cv2.imwrite(f'camera_frame_{len(tracker.trajectories[0])}.jpg', result_frame)
                    print("已保存当前帧")
                elif key == ord('r'):
                    # 重置轨迹
                    tracker.reset_trajectories()
                    print("轨迹已重置")
    
    except KeyboardInterrupt:
        print("\n用户中断处理")
    
    finally:
        # 清理资源
        cap.release()
        cv2.destroyAllWindows()
        
        # 保存轨迹数据
        if save_trajectory and any(tracker.trajectories.values()):
            tracker.save_trajectories("camera_trajectory.json")
            tracker.plot_trajectories("camera_trajectory_plot.png")
            print("轨迹数据已保存")
        
        print("处理完成!")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='视频特征点追踪工具')
    parser.add_argument('--input', '-i', type=str, help='输入视频文件路径')
    parser.add_argument('--output', '-o', type=str, help='输出视频文件路径')
    parser.add_argument('--camera', '-c', action='store_true', help='使用摄像头实时处理')
    parser.add_argument('--no-preview', action='store_true', help='不显示预览窗口')
    parser.add_argument('--no-save', action='store_true', help='不保存轨迹数据')
    
    args = parser.parse_args()
    
    if args.camera:
        # 摄像头模式
        process_camera(not args.no_preview, not args.no_save)
    elif args.input:
        # 视频文件模式
        process_video(args.input, args.output, not args.no_preview, not args.no_save)
    else:
        print("请指定输入视频文件 (--input) 或使用摄像头模式 (--camera)")
        print("使用 --help 查看完整帮助信息")

if __name__ == "__main__":
    main()
