#!/usr/bin/env python3
from homography.goal_area_lines_detector import GoalAreaLinesDetector
from homography.line_detector import LineDetector
from homography import geometry
import cv2
import numpy as np
from homography.court_areas import CourtArea
from homography.rink_lines_detector import RinkLinesDetector


class GoalareaPointsDetector:
    """
    Detects the 4 key points for homography around the goal area
    in a floorball court using line detection and geometric analysis.
    """

    FRAME_WIDTH = 1920
    FRAME_HEIGHT = 1080
    GUIDE_POINT_OFFSET_A = 100
    GUIDE_POINT_OFFSET_B = 50
    LINE_MASK_THRESHOLD = 200
    HT_THRESHOLD = 80
    HT_MIN_LENGTH = 50
    HT_MAX_GAP = 30

    @classmethod
    def detect_points(cls, frame, gray_frame, mask):
        """
        Main method to detect goal area points using detected lines and geometric analysis.

        Args:
            frame (np.ndarray): Original BGR frame.
            gray_frame (np.ndarray): Grayscale version of the frame.
            mask (np.ndarray): Binary mask isolating the court.

        Returns:
            Tuple of (points, side):
                - points: np.ndarray of shape (4, 2) for the detected points.
                - side: CourtArea.LEFT or CourtArea.RIGHT indicating which side of the court is detected.
        """

        side = cls.get_side(gray_frame)
        if side is CourtArea.LEFT:
            # Flip frames
            gray_frame = cv2.flip(gray_frame, 1)
            frame = cv2.flip(frame, 1)
            mask = cv2.flip(mask, 1)

        edge_frame, line_mask = cls.get_white_lines_edges(gray_frame, mask)

        lines = LineDetector.detect_lines(edge_frame, threshold=cls.HT_THRESHOLD, minLineLenght=cls.HT_MIN_LENGTH, maxLineGap=cls.HT_MAX_GAP)
        lines = cls.preprocess_detected_lines(lines, line_mask)

        goal_area_lines, close_guide_point = GoalAreaLinesDetector.find_goal_area_lines(lines)
        if goal_area_lines is None:
            return None, None
        close_line, _, front_line = goal_area_lines

        far_line, back_line = cls.get_rink_lines(front_line, close_line, close_guide_point, mask, gray_frame)
        if far_line is None or back_line is None:
            return None, None

        points = cls.calculate_homography_points(front_line, close_line, back_line, far_line)
        if side is CourtArea.LEFT:
            # Flip points
            points[:, 0] = cls.FRAME_WIDTH - points[:, 0]

        return points, side


    @classmethod
    def preprocess_detected_lines(cls, lines, line_mask):
        """
        Preprocesses the detected lines by classifying, extending, and refining them.

        Args:
            lines (np.ndarray): Array of detected lines (each line is two endpoints).
            line_mask (np.ndarray): Binary mask used to line extension.

        Returns:
            np.ndarray: Array of refined and extended lines.
        """

        vertical, horizontal = geometry.split_by_m(lines)

        if len(vertical) > 0 and len(horizontal) > 0:
            vertical = geometry.extend_to_intersections(vertical, horizontal)
            vertical = geometry.extend_lines(vertical, 50, 0)
            horizontal = geometry.extend_lines(horizontal, 80, -1)
            lines = np.concatenate((vertical, horizontal))
            lines = geometry.extend_lines_under_mask(lines, line_mask, 10, 10)

        return lines

    @classmethod
    def get_rink_lines(cls, front_line, close_line, close_guide_point, mask, gray_frame):
        """
        Uses front and close goal area lines to estimate and extract far and back rink lines.

        Args:
            front_line (np.ndarray): Line closest to the opponent's side of goal area.
            close_line (np.ndarray): Line closest to the camera side of goal area.
            close_guide_point (np.ndarray): A reference point near the close goal line.
            mask (np.ndarray): Binary mask isolating the relevant play area.
            gray_frame (np.ndarray): Grayscale version of the video frame.

        Returns:
            tuple:
               - far_line (np.ndarray or None): Detected far rink line.
               - back_line (np.ndarray or None): Detected back rink line.
        """

        # Get guide points and directions for rinks positions
        front_line_sorted = sorted(front_line, key=lambda p: p[1])
        front_line_direction = geometry.get_direction_vector(front_line_sorted[1], front_line_sorted[0])
        close_line_sorted = sorted(close_line, key=lambda p: p[0])
        close_line_direction = geometry.get_direction_vector(close_line_sorted[0], close_line_sorted[1])

        back_line_guide_point = close_guide_point + cls.GUIDE_POINT_OFFSET_A*front_line_direction + cls.GUIDE_POINT_OFFSET_B*close_line_direction
        far_line_guide_point = front_line_sorted[0] + cls.GUIDE_POINT_OFFSET_A*front_line_direction

        far_line = RinkLinesDetector.get_rink_line(mask.copy(), front_line_direction, far_line_guide_point, -close_line_direction, gray_frame, threshold=100, minLineLenght=400, maxLineGap=120)
        back_line = RinkLinesDetector.get_rink_line(mask.copy(), close_line_direction, back_line_guide_point, front_line_direction, gray_frame, threshold=110, minLineLenght=300, maxLineGap=120)

        return far_line, back_line


    @classmethod
    def calculate_homography_points(cls, front_line, close_line, back_line, far_line):
        """
        Calculates the 4 points by finding intersections of the goal area/rink lines.

        Returns:
            np.ndarray: Array of 4 points in image coordinates.
        """
        close_line_p = geometry.get_line_parameters(close_line)
        far_line_p = geometry.get_line_parameters(far_line)
        front_line_p = geometry.get_line_parameters(front_line)
        back_line_p = geometry.get_line_parameters(back_line)

        p1 = np.int32(geometry.get_lines_intersection(close_line_p, front_line_p))
        p2 = np.int32(geometry.get_lines_intersection(close_line_p, back_line_p))
        p3 = np.int32(geometry.get_lines_intersection(back_line_p, far_line_p))
        p4 = np.int32(geometry.get_lines_intersection(front_line_p, far_line_p))

        return np.float32([p1, p2, p3, p4])

    @classmethod
    def get_white_lines_edges(cls, image, mask):
        """
        Extracts white edges from the grayscale image using the mask.

        Args:
            image (np.ndarray): Grayscale image.
            mask (np.ndarray): Mask to isolate the playing area.

        Returns:
            edges: Canny edge map.
            line_mask: Binary mask showing strong white areas (likely lines).
        """
        kernel = np.ones((11, 11), dtype=np.uint8)
        smaller_mask = cv2.erode(mask, kernel, iterations=10)

        court_image = cv2.bitwise_and(image, image, mask=smaller_mask)
        _, line_mask = cv2.threshold(court_image, cls.LINE_MASK_THRESHOLD, 255, cv2.THRESH_BINARY)
        edges = cv2.Canny(line_mask, 100, 120)

        return edges, line_mask

    @classmethod
    def get_side(cls, gray_image):
        """
        Determines if the camera is facing the left or right goal area.

        Args:
            gray_image (np.ndarray): Grayscale image of the frame.

        Returns:
            CourtArea: Either LEFT or RIGHT based on line orientations.
        """
        edges = cv2.Canny(gray_image, 120, 150)
        lines = LineDetector.detect_lines(edges)
        lines = geometry.filter_lines_by_m_inside(lines, -5, 5)
        lines1, lines2 = geometry.split_by_m(lines)
        ms_1 = np.array([geometry.get_line_parameters(line)[0] for line in lines1])
        ms_2 = np.array([geometry.get_line_parameters(line)[0] for line in lines2])

        # choose average slope of the vertical lines
        if len(ms_1[np.abs(ms_1) > 0.01]) == 0 and len(ms_2[np.abs(ms_2) > 0.01]) == 0:
            return CourtArea.RIGHT
        elif len(ms_1[np.abs(ms_1) > 0.01]) == 0:
            avg_m = np.mean(ms_2[np.abs(ms_2) > 0.01])
        elif len(ms_2[np.abs(ms_2) > 0.01]) == 0:
            avg_m = np.mean(ms_1[np.abs(ms_1) > 0.01])
        else:
            avg_m_1 = np.mean(ms_1[np.abs(ms_1) > 0.01])
            avg_m_2 = np.mean(ms_2[np.abs(ms_2) > 0.01])
            avg_m = avg_m_1 if abs(avg_m_1) > abs(avg_m_2) else avg_m_2

        return CourtArea.RIGHT if avg_m > 0 else CourtArea.LEFT






