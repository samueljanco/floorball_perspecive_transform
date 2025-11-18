#!/usr/bin/env python3
from homography.center_points_detector import CirclePointsDetector
from homography.goal_area_points_detector import GoalareaPointsDetector
import cv2
import numpy as np
from homography.court_areas import CourtArea


class HomographyMatrixFinder:
    """
        Class for computing homography matrix to map court points from an image to a standard coordinate system.
    """

    CENTER_POINTS = np.float32([[300, 602], [906, 602], [906, 2], [300, 2]])
    GOALAREA_LEFT_POINTS = np.float32([[204, 376], [2, 376], [2, 2], [204, 2]])
    GOALAREA_RIGHT_POINTS = np.float32([[1002, 376], [1204, 376], [1204, 2], [1002, 2]])
    COURT_MASK_THRESHOLD_FACTOR = 0.7
    @classmethod
    def find_matrix(cls, frame):
        """
        Computes the homography matrix for a given frame by detecting court points.

        Args:
            frame: Input image frame (BGR format)

        Returns:
            numpy.ndarray: 3x3 homography matrix if points are detected, None otherwise
        """
        court_frame, gray_court_frame, mask = cls.preprocess_frame(frame)
        if court_frame is not None:
            court_area = CourtArea.CENTER
            source_points = CirclePointsDetector.detect_points(court_frame, gray_court_frame, mask)

            if source_points is None:
                print("No center points found.")
                source_points, court_area = GoalareaPointsDetector.detect_points(court_frame, gray_court_frame, mask)

            if source_points is not None:
                matrix = cv2.getPerspectiveTransform(source_points, cls.get_target_points(court_area))
                return matrix

            print("No goal area points found.")
        return None

    @staticmethod
    def get_target_points(court_area):
        """
        Returns target points for the specified court area.

        Args:
            court_area: Enum indicating the court area (CENTER, LEFT, or RIGHT)

        Returns:
            numpy.ndarray: Array of target points for perspective transformation
        """
        if court_area is CourtArea.LEFT:
            return HomographyMatrixFinder.GOALAREA_LEFT_POINTS
        elif court_area is CourtArea.CENTER:
            return HomographyMatrixFinder.CENTER_POINTS
        else:
            return HomographyMatrixFinder.GOALAREA_RIGHT_POINTS

    @classmethod
    def preprocess_frame(cls, frame):
        """
        Preprocesses the input frame to extract the court region and create a mask.

        Args:
            frame: Input image frame (BGR format)

        Returns:
            tuple: (court_frame, gray_court_frame, convex_hull_mask) or (None, None, None) if preprocessing fails
        """
        gray_court_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_court_frame = cv2.normalize(gray_court_frame, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        _, mask = cv2.threshold(gray_court_frame, np.mean(gray_court_frame) * cls.COURT_MASK_THRESHOLD_FACTOR, 255, cv2.THRESH_BINARY)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.dilate(mask, kernel)
        mask = cv2.erode(mask, kernel, iterations=5)

        largest_contour_mask, convex_hull_mask = cls.get_largest_contour(mask)
        if largest_contour_mask is None:
            return None, None, None

        gray_court_frame = cv2.bitwise_and(gray_court_frame, gray_court_frame, mask=convex_hull_mask)
        court_frame = cv2.bitwise_and(frame, frame, mask=convex_hull_mask)

        return court_frame, gray_court_frame, convex_hull_mask

    @classmethod
    def get_largest_contour(cls, binary_mask):
        """
        Finds the largest contour in the binary mask and creates its convex hull.

        Args:
            binary_mask: Binary image mask

        Returns:
            tuple: (largest_contour_mask, hull_mask) or (None, None) if no contours are found
        """
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, None

        largest_contour = max(contours, key=cv2.contourArea)
        largest_contour_mask = np.zeros_like(binary_mask)
        cv2.drawContours(largest_contour_mask, [largest_contour], -1, 255, thickness=cv2.FILLED)

        hull_mask = np.zeros_like(binary_mask)
        convexHull = cv2.convexHull(largest_contour)
        cv2.drawContours(hull_mask, [convexHull], -1, 255, thickness=cv2.FILLED)

        kernel = np.ones((5, 5), np.uint8)
        hull_mask = cv2.dilate(hull_mask, kernel, iterations=15)

        return largest_contour_mask, hull_mask

