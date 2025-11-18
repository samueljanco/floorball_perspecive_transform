#!/usr/bin/env python3
import cv2
import numpy as np
from ball_detection.ball_model import BallTrackerNet
import torch
from trajectory_point import TrajectoryPoint

class BallDetector:
    """
    Detects the ball in video frames using a deep learning model (TrackNet).
    It uses the current and two previous frames for prediction.
    """

    DEVICE = 'cpu'
    HEIGHT = 360
    WIDTH = 640
    BALL_COLOR = (255, 255, 255)
    BALL_CLASS = -1
    model = None
    frame_prev = None
    frame_preprev = None


    def __init__(self, model_path='./ball_detection/model/model_best.pt'):
        """
        Initializes the model from a pre-trained checkpoint if not already loaded.
        """
        if self.model is None:
            self.model = BallTrackerNet()
            self.model.load_state_dict(torch.load(model_path, map_location=self.DEVICE))
            self.model = self.model.to(self.DEVICE)
            self.model.eval()

    def detect_ball(self, frame):
        """
        Detects the ball in the given frame using three consecutive frames as input.

        Args:
            frame (np.ndarray): Current video frame (BGR image).

        Returns:
            TrajectoryPoint: Coordinates of the detected ball or a default point if undetected.
        """
        point = TrajectoryPoint(color=self.BALL_COLOR, player_class=self.BALL_CLASS)
        if self.frame_preprev is not None:
            img = cv2.resize(frame, (self.WIDTH, self.HEIGHT))
            img_prev = cv2.resize(self.frame_prev, (self.WIDTH, self.HEIGHT))
            img_preprev = cv2.resize(self.frame_preprev, (self.WIDTH, self.HEIGHT))
            imgs = np.concatenate((img, img_prev, img_preprev), axis=2)
            imgs = imgs.astype(np.float32) / 255.0
            imgs = np.rollaxis(imgs, 2, 0)
            inp = np.expand_dims(imgs, axis=0)

            out = self.model(torch.from_numpy(inp).float().to(self.DEVICE))
            output = out.argmax(dim=1).detach().cpu().numpy()
            x_pred, y_pred = self.postprocess(output)

            if x_pred is not None:
                x_pred = 1.5 * x_pred
                y_pred = 1.5 * y_pred

                point = TrajectoryPoint(np.array([x_pred, y_pred]), self.BALL_COLOR, self.BALL_CLASS)

        self.store_frame(frame)

        return point


    def postprocess(self, feature_map, scale=2):
        """
        Post-processes the model's output to detect a circle (the ball) in the heatmap.

        Args:
            feature_map (np.ndarray): Output heatmap from the model.
            scale (int): Factor to scale coordinates back to original size.

        Returns:
            (x, y): Tuple of ball coordinates, or (None, None) if not found.
        """
        feature_map *= 255
        feature_map = feature_map.reshape((self.HEIGHT, self.WIDTH))
        feature_map = feature_map.astype(np.uint8)
        ret, heatmap = cv2.threshold(feature_map, 127, 255, cv2.THRESH_BINARY)
        circles = cv2.HoughCircles(heatmap, cv2.HOUGH_GRADIENT, dp=1, minDist=1, param1=50, param2=2, minRadius=2, maxRadius=7)
        x, y = None, None
        if circles is not None:
            if len(circles) == 1:
                x = circles[0][0][0] * scale
                y = circles[0][0][1] * scale
        return x, y

    def store_frame(self, frame):
        """
        Updates the internal frame buffer to keep the last two frames.

        Args:
           frame (np.ndarray): The current frame to store.
        """
        self.frame_preprev = self.frame_prev
        self.frame_prev = frame

