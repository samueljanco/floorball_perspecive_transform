#!/usr/bin/env python3
import cv2
import numpy as np


class LineDetector:
    """
    A utility class for detecting straight lines in an image using the Hough Transform.
    """

    @classmethod
    def detect_lines(cls, edges, threshold=100, minLineLenght=60, maxLineGap=5):
        """
        Detects straight lines in an edge-detected image using the probabilistic Hough Line Transform.

        Args:
        edges (np.ndarray): Binary image (usually result of edge detection like Canny).
        threshold (int): Minimum number of intersections (votes) in Hough space to detect a line.
        minLineLenght (int): Minimum length of line segments to be detected.
        maxLineGap (int): Maximum allowed gap between points on the same line to link them.

        Returns:
        np.ndarray or None: An array of detected lines, where each line is represented
                           as [[[x1, y1], [x2, y2]]]. Returns None if no lines are found.
        """

        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold, minLineLength=minLineLenght, maxLineGap=maxLineGap)
        if lines is not None:
            lines = np.int32([[[line[0][0], line[0][1]], [line[0][2], line[0][3]]] for line in lines])

        return lines

