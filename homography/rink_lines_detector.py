#!/usr/bin/env python3
import numpy as np
import cv2
from homography import geometry
from homography.line_detector import LineDetector


class RinkLinesDetector:
    """
    The class is responsible for detecting straight rink edge lines using image processing techniques.
    """

    FRAME_WIDTH = 1920
    FRAME_HEIGHT = 1080
    LIGHT_IMAGE_EDGE_PARAMS = [70, 90]
    DARK_IMAGE_EDGE_PARAMS = [30, 80]
    RELAXATION_FACTOR = 0.8

    @classmethod
    def get_rink_line(cls, mask, line_direction, line_point, aux_direction, gray_image, mask_width=400, threshold=100, minLineLenght=300, maxLineGap=120, min_mask_width=500):
        """
        Detects a rink line in a floorball court.

        Args:
            mask (np.ndarray): Binary mask isolating rink/ice region.
            line_direction (np.ndarray): Direction vector of the target line.
            line_point (np.ndarray): Starting reference point for the line search.
            aux_direction (np.ndarray): Perpendicular vector to line_direction.
            gray_image (np.ndarray): Grayscale frame image.
            mask_width (int): Half-width of the mask region perpendicular to line.
            threshold (int): Hough transform threshold.
            minLineLenght (int): Minimum line length for detection.
            maxLineGap (int): Max gap allowed in line detection.
            min_mask_width (int): Minimum visible width required for the mask.

        Returns:
            np.ndarray or None: Detected rink line as two endpoints, or None if not found.
        """
        rink_line_mask, last_point, side_lines = cls.get_rink_mask(mask, line_direction, line_point, aux_direction, mask_width, min_mask_width)
        if rink_line_mask is None:
            return None
        rink_line_frame = cv2.bitwise_and(gray_image, gray_image, mask=rink_line_mask)

        edge_params = cls.DARK_IMAGE_EDGE_PARAMS if gray_image.mean() < 90 else cls.LIGHT_IMAGE_EDGE_PARAMS
        edges = cv2.Canny(rink_line_frame, *edge_params)

        kernel = np.ones((3, 3), np.uint8)
        s_rink_line_mask = cv2.erode(rink_line_mask, kernel)
        edges = cv2.bitwise_and(edges, s_rink_line_mask)

        lines = cls.detect_rink_lines(edges, threshold=threshold, minLineLenght=minLineLenght, maxLineGap=maxLineGap)
        if lines is None:
            # Retry with relaxed parameters
            lines = cls.detect_rink_lines(edges, threshold=int(threshold*cls.RELAXATION_FACTOR), minLineLenght=int(minLineLenght*cls.RELAXATION_FACTOR), maxLineGap=maxLineGap)

        if lines is not None and len(lines) > 0:
            axis = geometry.get_line_parameters([last_point, last_point + line_direction])
            rink_line = geometry.get_closest_line_on_axis(lines, last_point, axis)
            return rink_line

        return None

    @classmethod
    def detect_rink_lines(cls, edges, threshold, minLineLenght, maxLineGap):
        """
        Detects and filters straight lines from the edge map using probabilistic Hough Transform.

        Args:
            edges (np.ndarray): Edge-detected image.
            threshold (int): Minimum number of votes to consider a line.
            minLineLenght (int): Minimum length of a line.
            maxLineGap (int): Maximum allowed gap between line segments.

        Returns:
            np.ndarray or None: Filtered array of line segments or None if none found.
        """
        lines = LineDetector.detect_lines(edges, threshold=threshold, minLineLenght=minLineLenght, maxLineGap=maxLineGap)
        if lines is not None:
            lines = geometry.filter_lines_by_m_inside(lines, -7, 7)
            lines = np.array(sorted(lines, key=lambda l: l[0][0]))

            if len(lines) > 1:
                lines = geometry.filter_lines_by_slope_deviation(lines, 1.5)

            if len(lines) > 0:
                return lines

        return None

    @classmethod
    def get_rink_mask(cls, mask, line_direction, line_point, aux_direction, mask_width=400, min_mask_width=500):
        """
        Builds a mask around the expected location of the rink line to focus detection.

        Args:
            mask (np.ndarray): Binary mask of the ice rink or field.
            line_direction (np.ndarray): Direction along which the line runs.
            line_point (np.ndarray): Starting anchor point for the line.
            aux_direction (np.ndarray): Perpendicular vector to the line (used to build width).
            mask_width (int): Half-width of the mask in pixels.
            min_mask_width (int): Minimum required width of the mask region.

        Returns:
            tuple:
                rink_line_mask (np.ndarray): Mask region to use for line detection.
                current_point (np.ndarray): Adjusted starting point used to generate mask.
                side_lines (np.ndarray): Two side boundary lines of the mask region.
        """
        rink_line_mask = None
        current_point = np.int32(line_point)

        offset = aux_direction * mask_width

        current_mask = mask.copy()
        p1_a = np.int32(current_point + offset)
        p1_b = np.int32(current_point - offset)
        cv2.line(current_mask, p1_a, p1_b, 0, 3)
        clipped_line = geometry.clip_line([p1_a, p1_b], mask.shape[1], mask.shape[0])

        if clipped_line is None or np.linalg.norm(clipped_line[0] - clipped_line[1]) < min_mask_width:
            current_point += np.int32(offset / 3)
            p1_a = np.int32(current_point + offset)
            p1_b = np.int32(current_point - offset)
            cv2.line(current_mask, p1_a, p1_b, 0, 3)
            clipped_line = geometry.clip_line([p1_a, p1_b], mask.shape[1], mask.shape[0])
            if clipped_line is None:
                return None, None, None

        p2_a = np.int32(p1_a + line_direction * cls.FRAME_WIDTH)
        p2_b = np.int32(p1_b + line_direction * cls.FRAME_WIDTH)

        cv2.line(current_mask, p1_a, p2_a, 0, 3)
        cv2.line(current_mask, p1_b, p2_b, 0, 3)

        # Find contours
        contours, _ = cv2.findContours(current_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        if not contours or len(contours) < 2:
            return None, None, None

        rink_line_contour = sorted(contours, key=cv2.contourArea)[-2]
        rink_line_mask = np.zeros_like(mask)
        cv2.drawContours(rink_line_mask, [rink_line_contour], -1, 255, thickness=cv2.FILLED)

        return rink_line_mask, current_point, np.array([[p1_a, p2_a], [p1_b, p2_b]])


