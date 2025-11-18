#!/usr/bin/env python3
from sklearn.cluster import KMeans
from ultralytics import YOLO
import numpy as np
import cv2
from trajectory_point import TrajectoryPoint


class PlayerDetector:
    """
    Detects and tracks players in video frames using a YOLO model.
    Also applies instance segmentation to extract player coordinates and colors.
    """

    MIN_PLAYER_CONF = 0.7
    model = YOLO('player_detection/model/best.pt')
    segmentation_model = YOLO("player_detection/model/yolo11s-seg.pt")


    def detect_players(self, frame):
        """
        Detects players in a frame using YOLO with tracking.

        Args:
           frame (np.ndarray): The video frame.

        Returns:
           List of (track_id, TrajectoryPoint) tuples representing detected players.
        """
        results = self.model.track(frame, conf=0.5, persist=True, iou=0.5, agnostic_nms=True)
        points = []

        if results[0].boxes is not None:
            player_with_ball_id = self.get_player_with_ball_id(results[0].boxes)
            for box in results[0].boxes:
                track_id = int(box.id[0]) if box.id is not None else None
                class_id = 0 if int(box.cls[0]) == 1 and track_id != player_with_ball_id else int(box.cls[0])
                player_point = self.get_player_point(frame, box, class_id)
                points.append((track_id, player_point))

        return points


    def get_player_with_ball_id(self, boxes):
        """
        Returns the ID of the player classified as holding the ball (class == 1).

        Args:
            boxes: YOLO box outputs.

        Returns:
            The ID of the player with the highest confidence classified as holding the ball.
        """
        ids = boxes.id[boxes.cls == 1]
        if len(ids) > 0:
            confs = boxes.conf[boxes.cls == 1]
            if max(confs).item() > self.MIN_PLAYER_CONF:
                return ids[np.argmax(confs)]
        return None

    def get_player_point(self, frame, box, player_class):
        """
        Extracts a TrajectoryPoint for a player, including position and color.

        Args:
            frame (np.ndarray): Original frame.
            box: Bounding box of the player.
            player_class (int): Class label.

        Returns:
            TrajectoryPoint containing position and color of the player.
        """

        # Bounding box
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        player_roi = frame[y1:y2, x1:x2]
        player_roi = cv2.normalize(player_roi, player_roi, 0, 255, cv2.NORM_MINMAX)

        player_mask = self.get_player_mask(player_roi)

        # Apply mask to extract player
        player = cv2.bitwise_and(player_roi, player_roi, mask=player_mask)

        # Extract color
        color = np.array(cv2.mean(player, mask=player_mask)[:3])

        if player_mask is not None:
            coordinates = self.get_player_coordinates(player_mask, x1, y2)
        else:
            coordinates = np.array([x1 + ((x2 - x1) / 2), y2])

        player_point = TrajectoryPoint(coordinates, color, player_class)

        return player_point

    def get_player_mask(self, player_roi):
        """
        Applies instance segmentation on the player ROI to get a binary mask.

        Args:
            player_roi (np.ndarray): Cropped player image.

        Returns:
            player_mask (np.ndarray): Binary mask of the largest segmented area.
        """
        results = self.segmentation_model(player_roi)

        largest_area = -1
        player_mask = None
        for result in results:
            masks = result.masks  # Segmentation masks
            if masks is not None:
                for i, mask in enumerate(masks.data):
                    # Convert mask to binary image
                    mask = mask.cpu().numpy().astype(np.uint8) * 255

                    # Resize mask to match frame size
                    mask = cv2.resize(mask, (player_roi.shape[1], player_roi.shape[0]))

                    # Find mask area
                    area = np.count_nonzero(mask)

                    # Keep only the largest mask
                    if area > largest_area:
                        largest_area = area
                        player_mask = mask

        if player_mask is None:
            print("fall back to k-means")
            color_masks = self.get_color_masks(player_roi)
            player_mask = sorted(color_masks, key=np.sum)[-2]

        return player_mask

    @staticmethod
    def get_player_coordinates(player_mask, x1, y2):
        """
        Computes the player's coordinates using the centroid of the mask.

        Args:
            player_mask (np.ndarray): Binary segmentation mask.
            x1 (int): X-coordinate of the left side of the bounding box.
            y2 (int): Y-coordinate of the bottom side of the bounding box.

        Returns:
            list: [x, y] coordinates of the player in the full frame.
        """
        moments = cv2.moments(player_mask)
        if moments["m00"] != 0:
            cx = int(moments["m10"] / moments["m00"])
            return [x1 + cx, y2 - 10]
        return None

    @classmethod
    def get_color_masks(cls, center_court_frame, k=3):
        """
        Performs KMeans clustering on the image to segment it into k regions.

        Args:
           center_court_frame (np.ndarray): RGB image of the court.
           k (int): Number of color clusters.

        Returns:
           np.ndarray: List of binary masks for each cluster.
        """
        img_rgb = cv2.cvtColor(center_court_frame, cv2.COLOR_BGR2RGB)
        pixels = img_rgb.reshape((-1, 3))

        # Apply KMeans clustering
        kmeans = KMeans(n_clusters=k, random_state=42)
        labels = kmeans.fit_predict(pixels)
        labels_image = labels.reshape(img_rgb.shape[:2])

        masks = []
        for i in range(k):
            mask = np.uint8((labels_image == i) * 255)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                jersey_mask = np.zeros_like(mask)
                cv2.drawContours(jersey_mask, [largest_contour], -1, 255, -1)
                masks.append(jersey_mask)
            else:
                masks.append(mask)

        return np.array(masks)





