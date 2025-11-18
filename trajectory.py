from trajectory_point import TrajectoryPoint
import numpy as np
import typing


class Trajectory:
    """
        Represents the movement path (trajectory) of an object (e.g., player or ball) across video frames.
        Stores a list of TrajectoryPoints and provides utility methods for manipulating and accessing trajectory data.
    """

    points: typing.List[TrajectoryPoint]
    class_id: int
    color: typing.Tuple[int] = None

    def __init__(self, class_id=None, start_padding=0):
        """
            Initializes a trajectory.

            Args:
                class_id (int): Class identifier for the object.
                start_padding (int): Number of empty points to pre-fill the trajectory (used for alignment).
        """
        self.class_id = class_id
        self.points = [TrajectoryPoint() for _ in range(start_padding)]

    def get_path_color(self):
        """
            Determines the average color of the path unless a fixed color is set.

            Returns:
                np.ndarray or tuple: RGB color value as a numpy array or the predefined color tuple.
        """
        if self.color is None:
            colors = np.array([point.color for point in self.points if point.color is not None])
            if len(colors) == 1:
                return colors[0]
            mean = np.mean(colors, axis=0)
            dists = np.linalg.norm(colors - mean, axis=1)
            mean_dist = np.mean(dists)
            std_dist = np.std(dists)
            threshold = mean_dist + 2 * std_dist
            return np.mean(colors[dists < threshold], axis=0)
        return self.color

    def set_path_coordinates(self, coordinates):
        """
            Sets new coordinates to existing points in the trajectory.

            Args:
                coordinates (np.ndarray): Array of new coordinates to assign.
        """
        assert len(coordinates) == len(self.points), "lengths of points must match"

        for i in range(len(coordinates)):
            self.points[i].coordinates = coordinates[i]
