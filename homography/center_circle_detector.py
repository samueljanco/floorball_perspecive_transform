#!/usr/bin/env python3
import cv2
import numpy as np
from sklearn.cluster import KMeans
from homography import geometry


class CenterCircleDetector:
    """
    Detects the center circle (typically an ellipse) in a floorball court image using
    color clustering and shape analysis.
    """

    MIN_CONTOUR_AREA = 150
    MIN_ELLIPSE_SLOPE = -0.3
    MAX_ELLIPSE_SLOPE = 0.3
    MIN_ELLIPSE_SIZE = 5000
    MAX_ELLIPSE_SIZE = 50000
    MIN_ELLIPSE_RATIO = 2.5
    MAX_ELLIPSE_RATIO = 5.5

    @classmethod
    def find_ellipse(cls, center_court_frame, score_threshold=0.8):
        """
        Attempts to find the best ellipse representing the center circle in the court frame.

        Args:
            center_court_frame (np.ndarray): Input image frame containing the center of the court.
            score_threshold (float): Minimum required overlap score to consider a valid ellipse.

        Returns:
            tuple or None: Ellipse parameters (center, axes, angle) or None if not found.
        """
        color_masks = cls.get_color_masks(center_court_frame)
        best_ellipse = None
        best_score = 0
        for ellipse_mask in color_masks:
            max_contour, ellipse_mask = cls.process_ellipse_mask(ellipse_mask)
            if max_contour is None:
                continue

            if len(max_contour) >= 5:
                ellipse_contour, ellipse = cls.ellipse_refinement(ellipse_mask.shape, max_contour)
                if ellipse is not None:
                    score = cls.evaluate_ellipse(ellipse, ellipse_mask, ellipse_contour)
                    if score is None:
                        continue

                    if score > best_score and score > score_threshold:
                        best_ellipse = ellipse
                        best_score = score

        return best_ellipse

    @classmethod
    def get_color_masks(cls, center_court_frame, k = 10):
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
            ellipse_mask = np.uint8((labels_image == i) * 255)
            masks.append(ellipse_mask)

        return np.array(masks)

    @classmethod
    def process_ellipse_mask(cls, ellipse_mask):
        """
        Extracts the largest valid contour from a mask and connects disjoint parts.

        Args:
           ellipse_mask (np.ndarray): Binary mask.

        Returns:
           tuple: (max_contour, connected_mask) or (None, None)
        """
        contours, _ = cv2.findContours(ellipse_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS)
        if contours is None:
            return None, None

        contours = [contour for contour in contours if cv2.contourArea(contour) > cls.MIN_CONTOUR_AREA]
        contours, centroids = cls.filter_contours_by_centroid_deviation(contours)

        if contours is not None and len(contours) > 0:
            ellipse_mask = cls.get_connected_mask(contours, centroids, ellipse_mask.shape)

            contours, _ = cv2.findContours(ellipse_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                return contours[0], ellipse_mask

        return None, None

    @classmethod
    def filter_contours_by_centroid_deviation(cls, contours, threshold=50):
        """
        Filters contours based on how far their centroid deviates from the weighted mean Y-position.

        Args:
            contours (list): List of contours.
            threshold (float): Maximum vertical deviation allowed.

        Returns:
            tuple: (filtered_contours, centroids) or (None, None)
        """
        centroids, mean_y = geometry.get_contour_centroids_weighted_mean_y(contours)

        if mean_y is not None:
            # Filter contours based on deviation from weighted mean
            indices = abs(centroids[:, 1] - mean_y) <= threshold
            contours = [contours[i] for i in range(len(indices)) if indices[i]]
            centroids = centroids[indices]

            if len(contours) > 0:
                return contours, centroids

        return None, None

    @classmethod
    def get_connected_mask(cls, contours, centroids, mask_shape):
        """
        Creates a mask by connecting contours with lines between their centroids.

        Args:
           contours (list): Contours to connect.
           centroids (np.ndarray): Corresponding centroid coordinates.
           mask_shape (tuple): Shape of the output mask.

        Returns:
           np.ndarray: Binary mask with connected components.
        """
        connection_points = cls.get_connection_points(contours, centroids)
        ellipse_mask = np.zeros(mask_shape, dtype=np.uint8)
        cv2.drawContours(ellipse_mask, contours, -1, (255), -1)
        for i in range(len(contours) - 1):
            cv2.line(ellipse_mask, np.int32(connection_points[i]), np.int32(connection_points[i + 1]), (255), 3)

        return ellipse_mask

    @classmethod
    def get_connection_points(cls, contours, centroids):
        """
        For each contour, return the closest point to the centroid that lies on the contour.

        Args:
           contours (list): List of contours.
           centroids (np.ndarray): List of centroids.

        Returns:
           np.ndarray: List of connection points.
        """
        connection_points = []
        for i in range(len(contours)):
            dist_to_contour = cv2.pointPolygonTest(contours[i], centroids[i], measureDist=False)
            if dist_to_contour >= 0:
                connection_points.append(centroids[i])
            else:
                connection_point = min(contours[i], key=lambda p: np.linalg.norm(p - centroids[i]))[0]
                connection_points.append(connection_point)

        return np.array(connection_points)

    @classmethod
    def ellipse_refinement(cls, mask_shape, contour):
        """
        Refines a contour to better approximate an ellipse.

        Args:
           mask_shape (tuple): Shape of the binary mask.
           contour (np.ndarray): Initial contour.

        Returns:
           tuple: (refined_contour, fitted_ellipse) or (None, None)
        """

        filtered_contour = cls.filter_ellipse_contour_points(mask_shape, contour)
        smooth_contour = cls.smooth_contour(filtered_contour, mask_shape)
        if smooth_contour is None or len(smooth_contour) < 5:
            return None, None

        contour = cls.threshold_contour(smooth_contour, filtered_contour, mask_shape)
        if len(contour) > 5:
            contour_mask = np.zeros(mask_shape)
            cv2.drawContours(contour_mask, [contour], -1, 255, thickness=1)
            ellipse = cv2.fitEllipse(contour)
            return contour, ellipse

        return None, None

    @classmethod
    def threshold_contour(cls, contour, filtered_contour, mask_shape):
        """
        Filters out points not aligned with the approximate fitted ellipse.

        Args:
           contour (np.ndarray): Original contour.
           filtered_contour (np.ndarray): Filtered contour points.
           mask_shape (tuple): Shape of the mask.

        Returns:
           np.ndarray: Filtered contour points.
        """
        approx_ellipse = cv2.fitEllipse(contour)

        # Create threshold mask
        threshold_mask = np.zeros(mask_shape)
        cv2.ellipse(threshold_mask, approx_ellipse, 255, 15)

        contour_mask = np.zeros_like(threshold_mask)
        cv2.drawContours(contour_mask, [filtered_contour], -1, 255, thickness=1)
        thresholded_contour_mask = cv2.bitwise_and(contour_mask, threshold_mask)

        # Extract the contour points
        filtered_points = []
        for point in filtered_contour:
            x, y = point[0]
            if thresholded_contour_mask[y, x] > 0:
                filtered_points.append([[x, y]])

        return np.array(filtered_points)

    @classmethod
    def smooth_contour(cls, contour, mask_shape):
        """
        Applies morphological operations to smooth the contour shape.

        Args:
            contour (np.ndarray): Contour to smooth.
            mask_shape (tuple): Shape of the mask.

        Returns:
            np.ndarray: Smoothed contour or None if no result.
        """
        result = np.zeros(mask_shape, dtype=np.uint8)
        cv2.drawContours(result, [contour], -1, (255), -1)

        smooth_ellipse = result.copy()
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5))
        smooth_ellipse = cv2.morphologyEx(smooth_ellipse, cv2.MORPH_CLOSE, kernel, iterations=10)
        smooth_ellipse = cv2.morphologyEx(smooth_ellipse, cv2.MORPH_OPEN, kernel, iterations=10)
        contours, _ = cv2.findContours(smooth_ellipse, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        return max(contours, key=cv2.contourArea) if contours else None

    @classmethod
    def filter_ellipse_contour_points(cls, mask_shape, contour):
        """
        Extracts the topmost and bottommost contour points in each column.

        Args:
           mask_shape (tuple): Shape of the image.
           contour (np.ndarray): Contour to process.

        Returns:
           np.ndarray: Filtered contour.
        """
        countour_frame = np.zeros(mask_shape)
        cv2.drawContours(countour_frame, [contour], -1, (255), 1)

        top_contour = []
        bottom_contour = []

        # For each column (x-coordinate)
        for x in range(countour_frame.shape[1]):
            # Get the y-coordinates where the mask is non-zero
            ys = np.where(countour_frame[:, x] > 0)[0]
            if len(ys) > 0:
                # Keep only the topmost and bottommost pixel
                top_contour.append([[x, ys[0]]])
                bottom_contour.append([[x, ys[-1]]])

        # Connect the contour
        bottom_contour.reverse()
        filtered_contour = np.array(top_contour + bottom_contour)

        return filtered_contour

    @classmethod
    def evaluate_ellipse(cls, ellipse, ellipse_mask, ellipse_contour):
        """
        Evaluates whether a fitted ellipse matches geometric and visual criteria.

        Args:
           ellipse (tuple): Ellipse parameters.
           ellipse_mask (np.ndarray): Original mask.
           ellipse_contour (np.ndarray): Refined contour.

        Returns:
           float or None: Overlap score between fitted ellipse and contour mask, or None if filtered out.
        """
        box = cv2.boxPoints(ellipse)
        box = np.int32(box)

        # Filter ellipse by axis orientations
        m, _ = geometry.get_line_parameters([box[0], box[1]])
        if m < cls.MIN_ELLIPSE_SLOPE or m > cls.MAX_ELLIPSE_SLOPE:
            return None

        # Filter by size
        d1 = np.linalg.norm(box[0] - box[1])
        d2 = np.linalg.norm(box[1] - box[2])
        area = d1 * d2
        if area < cls.MIN_ELLIPSE_SIZE or area > cls.MAX_ELLIPSE_SIZE:
            return None

        # Filter by axis ratio
        ratio = d1 / d2
        if ratio < cls.MIN_ELLIPSE_RATIO or ratio > cls.MAX_ELLIPSE_RATIO:
            return None

        # Compute the overlap score
        contour_mask = np.zeros_like(ellipse_mask)
        cv2.drawContours(contour_mask, [ellipse_contour], -1, 255, -1)
        fitted_ellipse_mask = np.zeros_like(ellipse_mask)
        cv2.ellipse(fitted_ellipse_mask, ellipse, 255, -1)
        intersection = cv2.bitwise_and(contour_mask, fitted_ellipse_mask)
        score = np.sum(intersection) / np.sum(fitted_ellipse_mask)

        return score

