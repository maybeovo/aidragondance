import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
import json
import os

class ColorFeatureTracker:
    """颜色特征点追踪器"""
    
    def __init__(self, target_colors=None):
        """
        初始化追踪器
        
        Args:
            target_colors: 目标颜色列表，格式为 [(B, G, R), ...]
        """
        if target_colors is None:
            # 默认追踪红、绿、蓝三种颜色
            self.target_colors = [
                (0, 0, 255),    # 红色
                (0, 255, 0),    # 绿色
                (255, 0, 0)     # 蓝色
            ]
        else:
            self.target_colors = target_colors
            
        self.trajectories = {i: [] for i in range(len(self.target_colors))}
        self.color_tolerance = 30  # 颜色容差
        self.min_area = 50  # 最小区域面积
        self.max_area = 5000  # 最大区域面积
        
    def detect_color_features(self, frame):
        """
        检测帧中的颜色特征点
        
        Args:
            frame: 输入帧
            
        Returns:
            list: 检测到的特征点列表，每个元素为 (x, y, color_index)
        """
        features = []
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        for color_idx, (b, g, r) in enumerate(self.target_colors):
            # 将RGB转换为HSV
            target_hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0][0]
            
            # 定义颜色范围
            lower = np.array([max(0, target_hsv[0] - 10), 50, 50])
            upper = np.array([min(179, target_hsv[0] + 10), 255, 255])
            
            # 创建掩码
            mask = cv2.inRange(hsv, lower, upper)
            
            # 形态学操作
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            
            # 查找轮廓
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if self.min_area < area < self.max_area:
                    # 计算质心
                    M = cv2.moments(contour)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])
                        features.append((cx, cy, color_idx))
        
        return features
    
    def track_features(self, frame):
        """
        追踪特征点并更新轨迹
        
        Args:
            frame: 输入帧
            
        Returns:
            dict: 当前帧检测到的特征点
        """
        current_features = self.detect_color_features(frame)
        tracked_features = {}
        
        for x, y, color_idx in current_features:
            if color_idx not in tracked_features:
                tracked_features[color_idx] = []
            tracked_features[color_idx].append((x, y))
        
        # 更新轨迹
        for color_idx, points in tracked_features.items():
            if points:
                # 选择最接近上一帧位置的点
                if self.trajectories[color_idx]:
                    last_point = self.trajectories[color_idx][-1]
                    distances = [np.sqrt((x - last_point[0])**2 + (y - last_point[1])**2) 
                               for x, y in points]
                    best_point = points[np.argmin(distances)]
                else:
                    best_point = points[0]
                
                self.trajectories[color_idx].append(best_point)
        
        return tracked_features
    
    def draw_trajectories(self, frame):
        """
        在帧上绘制轨迹
        
        Args:
            frame: 输入帧
            
        Returns:
            frame: 绘制了轨迹的帧
        """
        result_frame = frame.copy()
        
        for color_idx, trajectory in self.trajectories.items():
            if len(trajectory) > 1:
                # 绘制轨迹线
                color = self.target_colors[color_idx]
                for i in range(1, len(trajectory)):
                    cv2.line(result_frame, 
                            tuple(map(int, trajectory[i-1])), 
                            tuple(map(int, trajectory[i])), 
                            color, 3)
                
                # 绘制当前点
                if trajectory:
                    cv2.circle(result_frame, 
                              tuple(map(int, trajectory[-1])), 
                              8, color, -1)
                    cv2.circle(result_frame, 
                              tuple(map(int, trajectory[-1])), 
                              12, (255, 255, 255), 2)
        
        return result_frame
    
    def get_trajectory_data(self):
        """
        获取轨迹数据
        
        Returns:
            dict: 轨迹数据
        """
        return {
            'trajectories': self.trajectories,
            'colors': self.target_colors,
            'frame_count': max([len(traj) for traj in self.trajectories.values()]) if any(self.trajectories.values()) else 0
        }
    
    def save_trajectories(self, filename):
        """
        保存轨迹到文件
        
        Args:
            filename: 保存文件名
        """
        data = self.get_trajectory_data()
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def plot_trajectories(self, save_path=None):
        """
        绘制轨迹图
        
        Args:
            save_path: 保存路径，如果为None则显示图像
        """
        plt.figure(figsize=(12, 8))
        
        for color_idx, trajectory in self.trajectories.items():
            if trajectory:
                trajectory = np.array(trajectory)
                color = np.array(self.target_colors[color_idx]) / 255.0
                plt.plot(trajectory[:, 0], trajectory[:, 1], 
                        color=color, linewidth=2, 
                        label=f'特征点 {color_idx + 1}')
                plt.scatter(trajectory[0, 0], trajectory[0, 1], 
                           color=color, s=100, marker='o', 
                           label=f'起点 {color_idx + 1}')
                plt.scatter(trajectory[-1, 0], trajectory[-1, 1], 
                           color=color, s=100, marker='s', 
                           label=f'终点 {color_idx + 1}')
        
        plt.xlabel('X 坐标 (像素)')
        plt.ylabel('Y 坐标 (像素)')
        plt.title('特征点轨迹图')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"轨迹图已保存到: {save_path}")
        else:
            plt.show()
    
    def reset_trajectories(self):
        """重置轨迹数据"""
        self.trajectories = {i: [] for i in range(len(self.target_colors))}
