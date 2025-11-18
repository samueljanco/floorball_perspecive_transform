from enum import Enum


class CourtArea(Enum):
    """
    An enumeration representing different spatial regions of a sports court.

    Attributes:
       LEFT (int): Represents the left side of the court.
       CENTER (int): Represents the center area of the court.
       RIGHT (int): Represents the right side of the court.
    """
    LEFT = 1
    CENTER = 2
    RIGHT = 3
