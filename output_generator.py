#!/usr/bin/env python3
import numpy as np
import typing
from trajectory import Trajectory
import cv2


class OutputGenerator:

    DARK_JERSEY_COLOR = (0,0,255)
    LIGHT_JERSEY_COLOR = (255, 0, 0)
    GOALTENDER_COLOR = (0, 0, 0)
    BALL_COLOR = (255, 255, 255)
    PLAYER_CIRCLE_SIZE = 15
    BALL_CIRCLE_SIZE = 8
    BALL_TRAJECTORY_ID = -1
    PLAYER_LABEL_ID = 1
    BG_PATH = "images\\court_scheme.png"
    OUTPUT_WIDTH = 1206
    OUTPUT_HEIGHT = 606
    FPS = 30
    CIRCLE_OUTLINE_COLOR = (0, 0, 0)

    @classmethod
    def generate_output(cls, trajectories: typing.Dict[int, Trajectory], output_filename):
        """
        Processes all player and ball trajectories and generates a visual output video.

        Args:
            trajectories (Dict[int, Trajectory]): Dictionary of trajectory ID to Trajectory objects.
            output_filename (str): Path to save the output video file.

        Returns:
            None
        """

        ids, colors = [], []
        for tid, trajectory in trajectories.items():
            cls.postprocess_trajectory(trajectory)
            cls.assign_trajectory_color(tid, trajectory, ids, colors)

        # cluster colours
        labels = cls.cluster_colours(np.array(colors))
        for i in range(len(ids)):
            trajectories[ids[i]].color = cls.DARK_JERSEY_COLOR if labels[i] == cls.PLAYER_LABEL_ID else cls.LIGHT_JERSEY_COLOR

        cls.write_output(trajectories, output_filename)



    @classmethod
    def postprocess_trajectory(cls, trajectory):
        """
        Cleans and smooths a single trajectory by removing outliers,
        interpolating missing data, and applying a moving average.

        Args:
            trajectory (Trajectory): The trajectory to process.

        Returns:
            None
        """
        coordinates = np.array([p.coordinates for p in trajectory.points])
        valid_indices = np.where(~np.isnan(coordinates).any(axis=1))[0]
        start = valid_indices[0]
        end = valid_indices[-1]

        points = coordinates[start:end + 1]
        points = cls.remove_outliers_with_window(points)
        if len(points) > 2 and not np.isnan(points).all():
            points = cls.interpolation(points)
            points = cls.moving_average_trajectory(points)
            coordinates[start:end + 1] = points

        trajectory.set_path_coordinates(coordinates)


    @classmethod
    def assign_trajectory_color(cls, tid, trajectory, ids, colors):
        """
        Assigns colors to each trajectory based on its class ID and
        prepares player IDs and colors for clustering.

        Args:
           tid (int): Trajectory ID.
           trajectory (Trajectory): Trajectory instance.
           ids (list): List of player trajectory IDs (output).
           colors (list): List of corresponding player colors (output).

        Returns:
           None
        """
        if trajectory.class_id in [0, 1]:
            ids.append(tid)
            colors.append(trajectory.get_path_color())
        elif trajectory.class_id == cls.BALL_TRAJECTORY_ID:
            trajectory.color = cls.BALL_COLOR
        else:
            trajectory.color = cls.GOALTENDER_COLOR

    @classmethod
    def write_output(cls, trajectories, output_filename):
        """
        Renders each frame using trajectory data and writes the output as a video.

        Args:
            trajectories (Dict[int, Trajectory]): Dictionary of trajectory ID to Trajectory objects.
            output_filename (str): Path to save the output video.

        Returns:
            None
        """
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_filename, fourcc, cls.FPS, (cls.OUTPUT_WIDTH, cls.OUTPUT_HEIGHT))

        for i in range(len(trajectories[1].points)):
            output = cv2.imread(cls.BG_PATH)

            for id in trajectories.keys():
                if id != cls.BALL_TRAJECTORY_ID:
                    if trajectories[id].points[i].is_valid():
                        cv2.circle(output, np.int32(trajectories[id].points[i].coordinates), cls.PLAYER_CIRCLE_SIZE,
                                   cls.CIRCLE_OUTLINE_COLOR, -1)
                        cv2.circle(output, np.int32(trajectories[id].points[i].coordinates), cls.PLAYER_CIRCLE_SIZE - 3,
                                   trajectories[id].color, -1)

            # Draw the ball on top of the players
            if trajectories[cls.BALL_TRAJECTORY_ID].points[i].is_valid():
                cv2.circle(output, np.int32(trajectories[cls.BALL_TRAJECTORY_ID].points[i].coordinates),
                           cls.BALL_CIRCLE_SIZE, cls.CIRCLE_OUTLINE_COLOR, -1)
                cv2.circle(output, np.int32(trajectories[cls.BALL_TRAJECTORY_ID].points[i].coordinates),
                           cls.BALL_CIRCLE_SIZE - 3, trajectories[cls.BALL_TRAJECTORY_ID].color, -1)

            out.write(output)
        out.release()

    @staticmethod
    def moving_average_trajectory(points, window_size=9):
        """
        Smooths trajectory points using a simple moving average.

        Args:
            points (np.ndarray): Array of 2D points (Nx2).
            window_size (int): Window size for moving average.

        Returns:
            np.ndarray: Smoothed 2D points.
        """
        # Pad at the ends to preserve original length
        pad = window_size // 2
        padded = np.pad(points, ((pad, pad), (0, 0)), mode='edge')

        # Apply moving average separately to x and y
        smoothed = np.vstack([
            np.convolve(padded[:, 0], np.ones(window_size) / window_size, mode='valid'),
            np.convolve(padded[:, 1], np.ones(window_size) / window_size, mode='valid')
        ]).T

        return smoothed

    @staticmethod
    def interpolation(points):
        """
        Interpolates missing (NaN) values in trajectory data.

        Args:
            points (np.ndarray): 2D array of coordinates with NaNs.

        Returns:
            np.ndarray: Interpolated 2D coordinates.
        """

        def nan_helper(y):
            return np.isnan(y), lambda z: z.nonzero()[0]

        if len(points) > 3:
            x = points[:, 0]
            y = points[:, 1]
            nons, yy = nan_helper(x)
            x[nons] = np.interp(yy(nons), yy(~nons), x[~nons])
            nans, xx = nan_helper(y)
            y[nans] = np.interp(xx(nans), xx(~nans), y[~nans])

            points = np.stack((x, y), axis=-1)
        return points

    @staticmethod
    def cluster_colours(colors):
        """
        Uses K-means to classify colors into two clusters (e.g., dark vs light jerseys).

        Args:
           colors (np.ndarray): Array of RGB color values (Nx3).

        Returns:
           np.ndarray: Cluster labels for each color (0 or 1).
        """
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(np.float32(colors), 2, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        labels = labels.flatten()

        dark_center = np.argmin(centers.sum(1))
        if dark_center == 1:
            labels = 1 - labels

        return labels

    @staticmethod
    def remove_outliers_with_window(trajectory, threshold=15.0):
        trajectory = np.vstack([np.array([np.nan, np.nan]), trajectory, np.array([np.nan, np.nan])])
        output = trajectory.copy()

        n = len(trajectory)
        for i in range(1, n - 1):
            window = trajectory[i - 1:i + 2]
            if np.isnan(window[0]).any() or np.isnan(window[2]).any() or np.linalg.norm(window[1] - window[0]) > threshold or np.linalg.norm(window[1] - window[2]) > threshold:
                output[i] = [np.nan, np.nan]

        return output[1:-1]
