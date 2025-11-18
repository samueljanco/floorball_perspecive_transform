import numpy as np
import cv2

"""
Geometry utility library for processing and analyzing lines, shapes, and contours
using NumPy and OpenCV. Includes functions for computing line parameters, checking
intersections, extending lines, filtering by slope, working with masks, and handling
ellipses and contours. Useful for image processing tasks like lane detection,
shape analysis, and geometric filtering.
"""


def are_similar_lines(seg1, seg2, max_slope_diff=0.01, max_intercept_diff=5, max_center_diff=300):
    """
    Determine if two line segments are similar based on slope, intercept, and distance between centers.

    Args:
        seg1, seg2: Tuples representing line segments ((x1, y1), (x2, y2))
        max_slope_diff: Maximum allowable difference in slope
        max_intercept_diff: Maximum allowable difference in y-intercept
        max_center_diff: Maximum allowable Euclidean distance between midpoints

    Returns:
        True if lines are similar, False otherwise.
    """
    m1, b1 = get_line_parameters(seg1)
    m2, b2 = get_line_parameters(seg2)

    if abs(m1 - m2) > max_slope_diff:
        return False

    if abs(b1 - b2) > max_intercept_diff:
        return False

    if np.linalg.norm(get_middle_of_segment(*seg1) - get_middle_of_segment(*seg2)) > max_center_diff:
        return False


    x1, x2, x3, x4 = sorted([seg1[0][0], seg1[1][0], seg2[0][0], seg2[1][0]])
    if (x1 == seg1[0][0] and x2 == seg1[1][0]) or (x1 == seg2[0][0] and x2 == seg2[1][0]):
        return False
    y1, y2, y3, y4 = sorted([seg1[0][1], seg1[1][1], seg2[0][1], seg2[1][1]])
    if (y1 == seg1[0][1] and y2 == seg1[1][1]) or (y1 == seg2[0][1] and y2 == seg2[1][1]):
        return False

    return True


def do_intersect(seg1, seg2):
    """
    Check if two line segments intersect using orientation tests.

    Args:
        seg1, seg2: Tuples of two points defining the segments.

    Returns:
        True if they intersect, else False.
    """
    p1, q1 = seg1
    p2, q2 = seg2

    o1 = orientation(p1, q1, p2)
    o2 = orientation(p1, q1, q2)
    o3 = orientation(p2, q2, p1)
    o4 = orientation(p2, q2, q1)

    if ((o1 != o2) and (o3 != o4)):
        return True

    if ((o1 == 0) and is_on_segment(p1, p2, q1)):
        return True

    if ((o2 == 0) and is_on_segment(p1, q2, q1)):
        return True

    if ((o3 == 0) and is_on_segment(p2, p1, q2)):
        return True

    if ((o4 == 0) and is_on_segment(p2, q1, q2)):
        return True

    return False


def orientation(p, q, r):
    """
    Find the orientation of an ordered triplet (p, q, r).

    Returns:
        0 → colinear, 1 → clockwise, 2 → counterclockwise
    """
    val = (float(q[1] - p[1]) * (r[0] - q[0])) - (float(q[0] - p[0]) * (r[1] - q[1]))
    if (val > 0):
        return 1
    elif (val < 0):
        return 2
    else:
        return 0

def is_on_segment(p, q, r):
    """
    Check if point q lies on the segment pr.
    """
    if ((q[0] <= max(p[0], r[0])) and (q[0] >= min(p[0], r[0])) and
            (q[1] <= max(p[1], r[1])) and (q[1] >= min(p[1], r[1]))):
        return True
    return False


def get_line_parameters(line):
    """
    Compute slope and y-intercept of a line segment.

    Returns:
       Tuple (m, b) where y = mx + b
    """
    m = (line[1][1] - line[0][1]) / (line[1][0] - line[0][0]) if (line[1][0] - line[0][0]) != 0 else (line[1][1] - line[0][1]) / 0.0001
    b = line[0][1] - m*line[0][0]
    if m == 0:
        m = 0.000001
    return (m, b)


def get_middle_of_segment(point1, point2):
    """
    Return the midpoint of a line segment defined by two points.
    """
    return np.array([(point1[0] + point2[0])/2, (point1[1] + point2[1])/2])


def get_segments_distance(seg1, seg2):
    """
    Estimate the perpendicular distance between the midpoints of two segments.

    Returns:
        Sum of perpendicular distances from midpoints to opposite lines.
    """
    line1 = get_line_parameters(seg1)
    line2 = get_line_parameters(seg2)

    mid1 = get_middle_of_segment(seg1[0], seg1[1])
    mid2 = get_middle_of_segment(seg2[0], seg2[1])

    p_line1 = get_perpendicular(line1, mid1)
    p_line2 = get_perpendicular(line2, mid2)

    p1 = get_lines_intersection(p_line1, line2)
    p2 = get_lines_intersection(p_line2, line1)

    d1 = np.linalg.norm(mid1 - p1)
    d2 = np.linalg.norm(mid2 - p2)

    return d1 + d2


def get_perpendicular(line, point):
    """
    Get the line perpendicular to the given line passing through a point.

    Returns:
        (slope, intercept) of the perpendicular line.
    """
    m = -(1/line[0])
    b = point[1] - m*point[0]
    return (m,b)


def get_lines_intersection(parameters1, parameters2):
    """
    Compute intersection point of two lines given their parameters.

    Returns:
        Intersection point as a NumPy array [x, y]
    """
    x = (parameters2[1] - parameters1[1]) / (parameters1[0] - parameters2[0]) if (parameters1[0] - parameters2[0]) != 0 else (parameters2[1] - parameters1[1]) / 0.01
    y = parameters1[0] * x + parameters1[1]
    return np.array([x, y])


def split_by_m(lines):
    """
    Split a list of lines into positive and negative slopes.

    Returns:
       Tuple of (positive_slope_lines, negative_slope_lines)
    """
    positive, negative = [], []
    for line in lines:
        m, _ = get_line_parameters(line)
        if m >= 0:
            positive.append(line)
        else:
            negative.append(line)
    return np.array(positive), np.array(negative)


def filter_lines_by_m_inside(lines, min_m, max_m):
    """
    Filter lines with slope within a given range (exclusive).
    """
    filtered = []
    for line in lines:
        m, _ = get_line_parameters(line)
        if min_m < m < max_m:
            filtered.append(line)

    return filtered


def filter_lines_by_m_outside(lines, min_m=-5.0, max_m=5.0):
    """
    Filter lines with slope outside a given range.
    """
    filtered_lines = []
    for line in lines:
        m, _ = get_line_parameters(line)
        if m < min_m or m > max_m:
            filtered_lines.append(line)

    return filtered_lines


def is_within_mask(mask, point):
    """
    Check if the given point is within the white area of the mask.
    """
    h, w = mask.shape
    x, y = point
    return 0 <= x < w and 0 <= y < h and mask[int(y), int(x)] > 0


def get_closest_line_on_axis(lines, point, axis):
    """
    Find the line from a list whose intersection with a given axis is closest to a point.

    Args:
        axis: Line parameters (slope, intercept)

    Returns:
        Closest line segment.
    """
    min_distance = np.inf
    min_line = None
    for line in lines:
        params = get_line_parameters(line)
        inter = get_lines_intersection(params, axis)
        dist = np.linalg.norm(inter - point)
        if dist < min_distance:
            min_distance = dist
            min_line = line

    return min_line


def extend_to_intersections(primary_lines, secondary_lines, threshold=300):
    """
   Extend primary lines to intersect with nearby secondary lines, if within a threshold.

   Returns:
       List of extended line segments.
   """
    lines = []

    for p_line in primary_lines:
        p_line_p = get_line_parameters(p_line)

        min_point_a = p_line[0]
        dist_a = np.inf
        min_point_b = p_line[1]
        dist_b = np.inf

        for s_line in secondary_lines:
            s_line_p = get_line_parameters(s_line)
            intersection = get_lines_intersection(p_line_p, s_line_p)

            d_a = np.linalg.norm(intersection - p_line[0])
            if d_a < min(threshold, dist_a) and ((p_line[0][1] < intersection[1] and np.linalg.norm(p_line[0] - p_line[1])/2 > d_a) or p_line[0][1] >= intersection[1]):
                dist_a = d_a
                min_point_a = intersection

            d_b = np.linalg.norm(intersection - p_line[1])
            if d_b < min(threshold, dist_b) and ((p_line[1][1] > intersection[1] and np.linalg.norm(p_line[0] - p_line[1])/2 > d_b) or p_line[1][1] <= intersection[1]):
                dist_b = d_b
                min_point_b = intersection

        p1 = p_line[0]
        if min_point_a[1] < p1[1]:
            p1 = min_point_a

        p2 = p_line[1]
        if min_point_b[1] > p2[1]:
            p2 = min_point_b

        lines.append([p1, p2])

    return np.int32(lines)


def extend_lines_under_mask(lines, mask, step=10, max_gap=60):
    """
    Extend line segments forward and backward while staying under the mask area.

    Returns:
        List of extended lines clipped under the mask.
    """
    lines = sorted(lines, key=lambda l: l[0][0])
    kernel = np.ones((3, 3), np.uint8)
    bigger_mask = cv2.dilate(mask, kernel, iterations=5)

    extended_lines = []
    for line in lines:
        p1 = np.array(line[0], dtype=int)
        p2 = np.array(line[1], dtype=int)

        direction = p2 - p1
        if np.linalg.norm(direction) == 0:
            extended_lines.append(line)
            continue

        direction = direction / np.linalg.norm(direction)

        curr_p1 = p1
        gap1 = 0
        curr_p1_gap = p1
        while gap1 < max_gap:
            while is_within_mask(bigger_mask, np.int32(curr_p1_gap)):
                curr_p1 = curr_p1_gap + -1 * step * direction
                curr_p1_gap = curr_p1
                gap1 = 0
            curr_p1_gap = curr_p1_gap + -1 * step * direction
            gap1 += step

        curr_p2 = p2
        gap2 = 0
        curr_p2_gap = p2
        while gap2 < max_gap:
            while is_within_mask(bigger_mask, np.int32(curr_p2_gap)):
                curr_p2 = curr_p2_gap + step * direction
                curr_p2_gap = curr_p2
                gap2 = 0

            curr_p2_gap = curr_p2_gap + step * direction
            gap2 += step

        extended_lines.append([curr_p1, curr_p2])

    return np.int32(extended_lines)


def extend_lines(lines, extension=100, side=0):
    """
    Extend each line in both or one direction by a fixed amount.

    Args:
        side: -1 = extend start only, 1 = end only, 0 = both sides
    """
    extended_lines = []
    for line in lines:
        direction = line[1] - line[0]
        if np.linalg.norm(direction) == 0:
            extended_lines.append(line)
            continue
        direction = direction / np.linalg.norm(direction)
        if side == -1:
            p1 = line[0] + -1 * extension * direction
            extended_lines.append([p1, line[1]])
        elif side == 1:
            p2 = line[1] + extension * direction
            extended_lines.append([line[0], p2])
        else:
            p1 = line[0] + -1 * extension * direction
            p2 = line[1] + extension * direction
            extended_lines.append([p1, p2])

    return np.int32(extended_lines)


def get_direction_vector(p1, p2):
    """
    Returns the normalized direction vector from point p1 to p2.
    """
    direction = p2 - p1
    norm = np.linalg.norm(direction)
    return direction / norm


def get_ellipse_diagonals(ellipse):
    """
    Return the two diagonal lines of a rotated rectangle (ellipse) as point pairs.
    """
    box = cv2.boxPoints(ellipse)
    box = np.int32(box)

    diagonal1 = [box[1], box[3]]
    diagonal2 = [box[0], box[2]]

    return diagonal1, diagonal2


def get_center_of_contour(contour):
    """
    Compute the center (centroid) of a contour using image moments.
    """
    M = cv2.moments(contour)

    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
    else:
        # Avoid division by zero if contour area is zero
        cx, cy = 0, 0

    return [cx, cy]


def clip_line(line, xmax, ymax, xmin=0, ymin=0):
    """
    Clip a line segment to a rectangular bounding box using Liang-Barsky algorithm.

    Returns:
        Clipped segment or None if outside.
    """
    x0, y0 = line[0]
    x1, y1 = line[1]
    dx = x1 - x0
    dy = y1 - y0

    p = [-dx, dx, -dy, dy]
    q = [x0 - xmin, xmax - x0, y0 - ymin, ymax - y0]

    u1 = 0.0
    u2 = 1.0

    for i in range(4):
        if p[i] == 0:
            if q[i] < 0:
                return None  # Line is parallel and outside
        else:
            t = q[i] / p[i]
            if p[i] < 0:
                u1 = max(u1, t)
            else:
                u2 = min(u2, t)

    if u1 > u2:
        return None  # Line is outside the rect

    clipped_start = [x0 + u1 * dx, y0 + u1 * dy]
    clipped_end = [x0 + u2 * dx, y0 + u2 * dy]
    return np.int32([clipped_start, clipped_end])


def filter_lines_by_slope_deviation(lines, threshold=2, return_indices=False):
    """
    Filter out lines whose slope is a statistical outlier (based on z-score).

    Args:
       threshold: Max z-score for inclusion.

    Returns:
       Filtered lines or boolean indices if return_indices=True.
    """
    slopes = np.array([get_line_parameters(line)[0] for line in lines])
    mean_x = np.mean(slopes)
    std_x = np.std(slopes)
    if std_x == 0.0:
        return []

    z_scores = (slopes - mean_x) / std_x
    indices = np.abs(z_scores) < threshold

    if return_indices:
        return indices

    return lines[indices]


def lines_have_opposite_slope(line1, line2):
    """
    Check if two lines have opposite slopes (i.e., product of slopes < 0).
    """
    m1, _ = get_line_parameters(line1)
    m2, _ = get_line_parameters(line2)
    return m1 * m2 < 0


def get_contour_centroids_weighted_mean_y(contours):
    """
    Compute the weighted average y-coordinate of contour centroids.

    Returns:
        Tuple of (list of centroids, weighted average y)
    """
    weighted_sum_y = 0
    total_area = 0
    centroids = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        cx, cy = get_center_of_contour(cnt)
        centroids.append([cx, cy])
        weighted_sum_y += cy * area
        total_area += area

    if total_area > 0:
        return np.array(centroids, dtype=float), weighted_sum_y / total_area

    return None, None
