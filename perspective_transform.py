#!/usr/bin/env python3
import typing
import numpy as np
from homography.homography_matrix_finder import HomographyMatrixFinder
from player_detection.player_detector import PlayerDetector
from trajectory import Trajectory
from trajectory_point import TrajectoryPoint
from ball_detection.ball_detector import BallDetector


class PerspectiveTransformer:
    """
    This class transforms 2D video frame detections (players and ball) into top-down coordinates
    using homography, and maintains trajectories of all detected entities across frames.
    """

    BALL_ID = -1
    PLAYER_WITH_BALL_CLASS = 1
    player_detector = PlayerDetector()
    ball_detector = BallDetector()
    trajectories: typing.Dict[int, Trajectory] = {}
    total_frames = 0
    timestamp = 0

    def __init__(self):
        """
        Initializes the PerspectiveTransformer.
        """
        self.trajectories[self.BALL_ID] = Trajectory(BallDetector.BALL_CLASS, 0)

    def transform_frame(self, frame):
        """
        Processes a single video frame:
        - Computes homography matrix
        - Detects players and ball
        - Transforms their coordinates to top-down view
        - Updates trajectories

        Args:
           frame (np.ndarray): The input video frame.
        """

        matrix = HomographyMatrixFinder.find_matrix(frame.copy())
        if matrix is not None:
            player_points = self.player_detector.detect_players(frame.copy())
            self.transform_coordinates(matrix, player_points)

            ball_point = self.ball_detector.detect_ball(frame)
            self.transform_coordinates(matrix, [(-1, ball_point)])

            seen_ids = [-1]
            for track_id, point in player_points:
                seen_ids.append(track_id)
                if track_id not in self.trajectories:
                    self.trajectories[track_id] = Trajectory(point.player_class, self.timestamp)

                self.trajectories[track_id].points.append(point)

                if not ball_point.is_valid() and point.player_class == self.PLAYER_WITH_BALL_CLASS:
                    ball_point.coordinates = point.coordinates

            for track_id in (self.trajectories.keys() - seen_ids):
                self.trajectories[track_id].points.append(TrajectoryPoint(player_class=self.trajectories[track_id].class_id))

            self.trajectories[self.BALL_ID].points.append(ball_point)
        else:
            # Add empty points
            for track_id in self.trajectories.keys():
                self.trajectories[track_id].points.append(TrajectoryPoint(player_class=self.trajectories[track_id].class_id))
            self.ball_detector.store_frame(frame)

        self.timestamp += 1

    def get_trajectories(self):
        """
        Returns:
           dict: Dictionary of all object trajectories, padded to match the current timestamp.
        """
        self.pad_trajectories()
        return self.trajectories

    def pad_trajectories(self):
        """
        Pads all trajectories so that their length matches the number of processed frames.
        """
        for id, trajectory in self.trajectories.items():
            if len(trajectory.points) < self.timestamp:
                trajectory.points.extend([TrajectoryPoint()] * (self.timestamp - len(trajectory.points)))
    @staticmethod
    def transform_coordinates(matrix, points):
        """
        Applies a homography matrix to a list of TrajectoryPoints to transform
        them into top-down coordinates.

        Args:
            matrix (np.ndarray): 3x3 homography matrix.
            points (list): List of (id, TrajectoryPoint) pairs.
        """

        coordinates = np.array([point.coordinates for _, point in points])

        # Add a dimension of 1 to the array to make it homogeneous coordinates
        coordinates = np.concatenate([coordinates, np.ones((coordinates.shape[0], 1))], axis=1)

        # Perform perspective transformation
        transformed_points = np.dot(matrix, coordinates.T).T

        # Normalize homogeneous coordinates
        transformed_points[:, 0] /= transformed_points[:, 2]
        transformed_points[:, 1] /= transformed_points[:, 2]

        transformed_coordinates = transformed_points[:, :2]
        for i in range(len(points)):
            points[i][1].coordinates = transformed_coordinates[i]

        return points

