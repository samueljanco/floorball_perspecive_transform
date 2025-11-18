import numpy as np


class TrajectoryPoint:
    """
    Represents a single point in a trajectory, including its position (coordinates),
    color (for visualization), and the class of the player or object it represents.
    """

    coordinates = None
    color = None
    player_class = None

    def __init__(self, coordinates=np.array([np.nan, np.nan]), color=None, player_class=None):
        """
        Initializes a TrajectoryPoint.

        Args:
            coordinates (np.ndarray): 2D coordinates of the point. Default is [np.nan, np.nan].
            color (tuple or None): RGB color tuple.
            player_class (int or None): Class identifier for the player.
        """
        self.coordinates = coordinates
        self.color = color
        self.player_class = player_class

    def is_valid(self):
        """
        Checks if the point is valid (i.e., not a placeholder with coordinates [0, 0]).

        Returns:
            bool: True if the point has non-zero coordinates, False otherwise.
        """
        return not np.isnan(self.coordinates).any()


