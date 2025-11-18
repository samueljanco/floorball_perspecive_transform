#!/usr/bin/env python3
from collections import Counter
import cv2
import numpy as np
from sklearn.cluster import DBSCAN
from homography import geometry
from homography.rink_lines_detector import RinkLinesDetector
from homography.line_detector import LineDetector
from homography.center_circle_detector import CenterCircleDetector


class CirclePointsDetector:
    """
    Detects the 4 key points for homography around the center circle
    in a floorball court using line detection and geometric analysis.
    """

    CIRCLE_FRAME_OFFSET_TOP = 400
    CIRCLE_FRAME_OFFSET_BOTTOM = 300
    FRAME_HEIGHT = 1080
    FRAME_WIDTH = 1920
    Y_CENTER_DEVIATION_THRESHOLD = 50
    MIN_CENTER_LINES_COUNT = 4
    MAX_LINE_MASK_THRESHOLD = 200
    LINE_MASK_THRESHOLD_FACTOR = 1.6
    MAX_ENDPOINT_OFFSET = 30
    CENTER_LINE_HT_THRESHOLD = 20
    CENTER_LINE_HT_MIN_LENGTH = 30
    CENTER_LINE_HT_MAX_GAP = 10
    FAR_RL_THRESHOLD = 175
    FAR_RL_MIN_LENGTH = 300
    FAR_RL_MAX_GAP = 80
    FAR_RL_MASK_WIDTH = 700
    CLOSE_RL_THRESHOLD = 175
    CLOSE_RL_MIN_LENGTH = 350
    CLOSE_RL_MAX_GAP = 80
    CLOSE_RL_MASK_WIDTH = 700

    @classmethod
    def detect_points(cls, frame, gray_frame, mask):
        """
        Detects four key points of the rink using the center circle and rink lines.

        Args:
            frame (np.ndarray): Original BGR frame from the video.
            gray_frame (np.ndarray): Grayscale version of the frame.
            mask (np.ndarray): Binary mask for isolating rink elements.

        Returns:
            np.ndarray or None: Array of 4 intersection points if successful, else None.
        """

        x_center_bounds, y_min, y_max = cls.get_center_line(frame, mask)
        if x_center_bounds is None:
            return None

        center_court_frame = cls.crop_frame_to_center_circle(frame, mask, x_center_bounds)

        ellipse = CenterCircleDetector.find_ellipse(center_court_frame)
        if ellipse is None:
            return None

        # Shift detected ellipse
        ellipse = ((int(ellipse[0][0] + x_center_bounds[0]), ellipse[0][1] + cls.CIRCLE_FRAME_OFFSET_TOP), ellipse[1], ellipse[2])

        box = cv2.boxPoints(ellipse)
        box = np.int32(box)
        if box[3][1] < y_min[1] or box[0][1] > y_max[1]:
            return None

        far_rink_line, close_rink_line = cls.find_rink_lines(ellipse, y_min, y_max, mask, gray_frame)
        if far_rink_line is None or close_rink_line is None:
            return None

        points = cls.calculate_homography_points(ellipse, far_rink_line, close_rink_line)
        return points

    @classmethod
    def calculate_homography_points(cls, ellipse, far_rink_line, close_rink_line):
        """
        Calculates the 4 points by finding intersections of the center circle diagonals/rink lines.

        Args:
            ellipse (tuple): Fitted ellipse parameters.
            far_rink_line (tuple): Line parameters for the far rink line.
            close_rink_line (tuple): Line parameters for the close rink line.

        Returns:
            np.ndarray: Array of 4 points in image coordinates.
        """

        diagonal1, diagonal2 = geometry.get_ellipse_diagonals(ellipse)
        diagonal1_p = geometry.get_line_parameters(diagonal1)
        diagonal2_p = geometry.get_line_parameters(diagonal2)
        far_rink_line_p = geometry.get_line_parameters(far_rink_line)
        close_rink_line_p = geometry.get_line_parameters(close_rink_line)

        # Find intersections
        p1 = geometry.get_lines_intersection(diagonal1_p, close_rink_line_p)
        p2 = geometry.get_lines_intersection(diagonal2_p, close_rink_line_p)
        p3 = geometry.get_lines_intersection(diagonal1_p, far_rink_line_p)
        p4 = geometry.get_lines_intersection(diagonal2_p, far_rink_line_p)

        return np.float32([p1, p2, p3, p4])

    @classmethod
    def get_center_line(cls, frame, mask, width=200):
        """
        Detects vertical center line of the rink using edge and line detection.

        Args:
            frame (np.ndarray): Original video frame.
            mask (np.ndarray): Binary rink mask.
            width (int): Width to consider for valid x-coordinate of center.

        Returns:
            tuple or (None, None, None):
                - x_bounds (np.ndarray): Approximate x-coordinate bounds of the center line region.
                - y_min (np.ndarray): Top-most point of center line cluster.
                - y_max (np.ndarray): Bottom-most point of center line cluster.
        """

        edges = cls.get_edges_for_line_detection(frame, mask)
        lines = LineDetector.detect_lines(edges, threshold=cls.CENTER_LINE_HT_THRESHOLD, minLineLenght=cls.CENTER_LINE_HT_MIN_LENGTH, maxLineGap=cls.CENTER_LINE_HT_MAX_GAP)
        lines = np.array(geometry.filter_lines_by_m_outside(lines))

        if len(lines) >= cls.MIN_CENTER_LINES_COUNT:
            centers = np.array([geometry.get_middle_of_segment(line[0], line[1]) for line in lines])
            y_centers = centers[:, 1]

            # Cluster lines by center's x-coordinate
            indices = cls.cluster_lines_by_centers_x(centers)
            middle_lines = lines[indices]
            if len(middle_lines) < cls.MIN_CENTER_LINES_COUNT:
                return None, None, None
            y_centers = y_centers[indices]

            # Filter by slope deviation
            indices = geometry.filter_lines_by_slope_deviation(middle_lines, 3, True)
            middle_lines = middle_lines[indices]
            if len(middle_lines) < cls.MIN_CENTER_LINES_COUNT:
                return None, None, None
            y_centers = y_centers[indices]

            # Discard cluster if deviation of its lines y-coordinates is less than threshold
            std_y = np.std(y_centers)
            if std_y < cls.Y_CENTER_DEVIATION_THRESHOLD:
                return None, None, None

            # Calculate final center lines coordinates
            points = middle_lines.reshape(-1, middle_lines.shape[-1])
            x_coord = np.int32(np.mean(points[:, 0]))
            if width < x_coord < edges.shape[1] - width:
                return np.array([
                    [max(0, x_coord - width), min(x_coord + width, frame.shape[1])],  # start and end x-coordinate of the center line appoximate region
                    min(points, key=lambda p: p[1]), # point with minimal y-coordinate of the center line cluster
                    max(points, key=lambda p: p[1])  # point with maximal y-coordinate of the center line cluster
                ], np.int32)

        return None, None, None


    @classmethod
    def get_edges_for_line_detection(cls, frame, mask):
        """
        Extracts strong edges in the masked grayscale frame.

        Args:
            frame (np.ndarray): Original BGR frame.
            mask (np.ndarray): Binary rink mask.

        Returns:
            np.ndarray: Canny edge-detected image.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.bitwise_and(gray, gray, mask=mask)
        _, line_mask = cv2.threshold(gray, min(np.mean(gray[gray != 0]) * cls.LINE_MASK_THRESHOLD_FACTOR, cls.MAX_LINE_MASK_THRESHOLD), 255, cv2.THRESH_BINARY)
        kernel = np.ones((5, 5), np.uint8)
        line_mask = cv2.dilate(line_mask, kernel)
        edges = cv2.Canny(line_mask, 20, 100)
        return edges

    @classmethod
    def cluster_lines_by_centers_x(cls, centers, eps=25):
        """
        Clusters line segments based on the x-coordinates of their center points.

        Args:
            centers (np.ndarray): Array of center points of line segments.
            eps (int): Maximum distance for clustering.

        Returns:
            np.ndarray: Boolean mask for the largest x-cluster.
        """
        x_reshaped = centers[:, 0].reshape(-1, 1)
        db = DBSCAN(eps=eps, min_samples=1).fit(x_reshaped)
        labels = db.labels_
        max_cluster_id = Counter(labels[labels != -1]).most_common(1)[0][0]

        return labels == max_cluster_id

    @classmethod
    def crop_frame_to_center_circle(cls, frame, mask, x_coordinates):
        """
        Crops the frame and mask to the region likely containing the center circle.

        Args:
            frame (np.ndarray): Original frame.
            mask (np.ndarray): Rink mask.
            x_coordinates (np.ndarray): Horizontal cropping bounds.

        Returns:
            np.ndarray: Cropped image section for center circle detection.
        """
        center_court_frame = cv2.bitwise_and(frame, frame, mask=mask)
        center_court_frame = center_court_frame[:, x_coordinates[0]:x_coordinates[1]]
        center_court_frame = center_court_frame[cls.CIRCLE_FRAME_OFFSET_TOP:-cls.CIRCLE_FRAME_OFFSET_BOTTOM]
        return center_court_frame

    @classmethod
    def find_rink_lines(cls, ellipse, y_min, y_max, mask, gray_court_image):
        """
        Attempts to detect the far and close rink lines.

        Args:
           ellipse (tuple): Fitted ellipse for center circle.
           y_min (np.ndarray): Top-most point of center line.
           y_max (np.ndarray): Bottom-most point of center line.
           mask (np.ndarray): Rink mask.
           gray_court_image (np.ndarray): Grayscale court image.

        Returns:
           tuple: (far_rink_line, close_rink_line) as line segments or (None, None) on failure.
        """

        box = cv2.boxPoints(ellipse)
        box = np.int32(box)

        primary_axis = np.array([geometry.get_middle_of_segment(box[0], box[3]), geometry.get_middle_of_segment(box[2], box[1])])
        secondary_axis = np.array([geometry.get_middle_of_segment(box[2], box[3]), geometry.get_middle_of_segment(box[0], box[1])])
        horizontal_direction = geometry.get_direction_vector(primary_axis[0], primary_axis[1])
        vertical_direction = geometry.get_direction_vector(secondary_axis[0], secondary_axis[1])

        endpoint_offset = min(abs(box[0][1] - box[3][1]) // 2, cls.MAX_ENDPOINT_OFFSET)
        far_guide_point = y_min + np.array([0, endpoint_offset])
        close_guide_point = y_max - np.array([0, endpoint_offset])
        far_rink_line = RinkLinesDetector.get_rink_line(mask.copy(), vertical_direction, far_guide_point, horizontal_direction, gray_court_image, 500, threshold=cls.FAR_RL_THRESHOLD, minLineLenght=cls.FAR_RL_MIN_LENGTH, maxLineGap=cls.FAR_RL_MAX_GAP, min_mask_width=cls.FAR_RL_MASK_WIDTH)
        close_rink_line = RinkLinesDetector.get_rink_line(mask.copy(), -vertical_direction, close_guide_point, horizontal_direction, gray_court_image, 500, threshold=cls.CLOSE_RL_THRESHOLD, minLineLenght=cls.CLOSE_RL_MIN_LENGTH, maxLineGap=cls.CLOSE_RL_MAX_GAP, min_mask_width=cls.CLOSE_RL_MASK_WIDTH)

        return far_rink_line, close_rink_line



