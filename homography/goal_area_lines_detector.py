#!/usr/bin/env python3
from homography import geometry
from homography.component_finder_dfs import ComponentFinderDFS
import numpy as np


class GoalAreaLinesDetector:

    FRAME_WIDTH = 1920
    FRAME_HEIGHT = 1080
    MAX_COMPONENT_LEN = 30
    MIN_GOALAREA_WIDTH = 200
    MAX_GOALAREA_WIDTH = 500


    @classmethod
    def find_goal_area_lines(cls, lines):
        """
        Detects the three lines defining a goal area (close line, far line, front line).

        Args:
            lines (np.ndarray): List of all detected lines in the image.

        Returns:
            tuple: (goal_area_lines, guide_point) or (None, None) if no valid set found.
        """
        lines = geometry.filter_lines_by_m_inside(lines, -5, 5)

        edges = cls.get_graph_edges_for_goal_area(lines)
        components = ComponentFinderDFS.get_components(np.array(lines), edges)

        goal_area_lines, guide_point = cls.get_best_goal_area_lines(components)
        if goal_area_lines is None:
            return None, None

        return goal_area_lines, guide_point

    @classmethod
    def get_best_goal_area_lines(cls, components):
        """
        Evaluates all line components and selects the one that best fits the geometry of a goal area.

        Returns:
           tuple: (goal_area_lines, guide_point) or (None, None) if no valid component found.
        """
        scores = []
        guide_points = []
        lines = []
        for component in components:
            if len(component) > cls.MAX_COMPONENT_LEN:
                continue

            vertical, horizontal = geometry.split_by_m(component)
            if len(vertical) < 1 or len(horizontal) < 2:
                scores.append(np.inf)
                lines.append([])
                guide_points.append([np.inf, np.inf])

            else:

                close_line, far_line = cls.get_side_lines(horizontal)
                if close_line is None or far_line is None:
                    scores.append(np.inf)
                    lines.append([])
                    guide_points.append([np.inf, np.inf])
                    continue

                similar_lines = np.array([line for line in horizontal if geometry.are_similar_lines(close_line, line, 0.1, 50)])
                guide_point = max(similar_lines.reshape(-1, 2), key=lambda p: p[0])

                front_line = cls.get_front_line(vertical, close_line, far_line)
                if front_line is None:
                    scores.append(np.inf)
                    lines.append([])
                    guide_points.append([np.inf, np.inf])
                    continue

                scores.append(cls.score_component(close_line, far_line))
                lines.append([close_line, far_line, front_line])
                guide_points.append(guide_point)

        if min(scores) == np.inf:
            return None, None

        max_index = scores.index(min(scores))
        return np.array(lines[max_index]), guide_points[max_index]

    @classmethod
    def score_component(cls, close_line, far_line):
        """
        Scores a goal area candidate based on how close its center is to an expected location.

        Args:
            close_line (np.ndarray): Line closest to the camera.
            far_line (np.ndarray): Opposite side line of the goal area.

        Returns:
            float: Lower scores are better. Penalizes misalignment from expected center.
        """
        p = geometry.get_middle_of_segment(close_line[0], far_line[1])
        target = [cls.FRAME_WIDTH * (2 / 3), cls.FRAME_HEIGHT * (1 / 2)]
        return 2 * np.abs(p[0] - target[0]) + np.abs(p[1] + target[1])

    @classmethod
    def get_front_line(cls, lines, close_line, far_line):
        """
        Finds a vertical line that intersects both the close and far side lines of the goal area.

        Args:
           lines (List[np.ndarray]): List of vertical lines.
           close_line (np.ndarray): Near horizontal side of the goal area.
           far_line (np.ndarray): Far horizontal side of the goal area.

        Returns:
           np.ndarray or None: Best front line or None if not found.
        """
        scores = []
        close_ext, far_ext = geometry.extend_lines([close_line, far_line], side=-1)
        for line in lines:
            if geometry.do_intersect(line, close_ext) and geometry.do_intersect(line, far_ext):
                scores.append(geometry.get_middle_of_segment(line[0], line[1])[0])
            else:
                scores.append(np.inf)

        if min(scores) < np.inf:
            max_index = scores.index(min(scores))
            return lines[max_index]
        return None

    @classmethod
    def get_side_lines(cls, lines):
        """
        Attempts to select the two horizontal side lines of the goal area from a list of horizontal lines.

        Strategy:
        - If only 2 lines: check if the distance between them is within expected range.
        - If more than 2: choose the pair with the largest valid separation.

        Args:
            lines (List[np.ndarray]): Candidate horizontal lines.

        Returns:
            tuple: (close_line, far_line) or (None, None) if not valid.
        """
        if len(lines) == 2:
            dist = geometry.get_segments_distance(lines[0], lines[1])
            if cls.MIN_GOALAREA_WIDTH > dist or dist > cls.MAX_GOALAREA_WIDTH:
                return None, None
            result = [lines[0], lines[1]]
        else:
            distances = cls.get_lines_distances(lines)
            if np.sum(distances) == 0:
                return None, None

            max_index = distances.index(max(distances))
            i_line = max_index // len(lines)
            j_line = (max_index % len(lines))
            result = [lines[i_line], lines[j_line]]

        result.sort(key=lambda l: geometry.get_middle_of_segment(l[0], l[1])[1])
        return result[1], result[0]

    @classmethod
    def get_lines_distances(cls, lines):
        """
        Computes pairwise distances between lines that have similar orientation.

        Args:
           lines (List[np.ndarray]): Horizontal line segments.

        Returns:
           List[float]: List of valid distances between similar, parallel lines.
        """
        distances = []
        for i in range(len(lines)):
            for j in range(len(lines)):
                if i != j:
                    m_i, _ = geometry.get_line_parameters(lines[i])
                    m_j, _ = geometry.get_line_parameters(lines[j])
                    if abs(m_i - m_j) > 0.2:
                        distances.append(0)
                    else:
                        dist = geometry.get_segments_distance(lines[i], lines[j])
                        distances.append(dist if cls.MIN_GOALAREA_WIDTH < dist < cls.MAX_GOALAREA_WIDTH else 0)
                else:
                    distances.append(0)
        return distances

    @classmethod
    def get_graph_edges_for_goal_area(cls, lines):
        """
        Builds a graph adjacency list where each line is a node connected to others if:
            - They intersect and have opposite slopes (forming corners), or
            - They are similar (parallel and close).

        Args:
            lines (List[np.ndarray]): All candidate line segments.

        Returns:
            List[List[int]]: Adjacency list representing the connectivity graph.
        """
        intersections = []
        for i in range(len(lines)):
            temp = []
            for j in range(len(lines)):
                if i != j and ((geometry.do_intersect(lines[i], lines[j]) and geometry.lines_have_opposite_slope(lines[i], lines[j])) or geometry.are_similar_lines(lines[i], lines[j])):
                    temp.append(j)
            intersections.append(temp)
        return intersections
