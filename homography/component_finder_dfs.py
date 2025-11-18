#!/usr/bin/env python3

class ComponentFinderDFS:
    """
    A utility class to find connected components (groups of connected lines)
    using Depth-First Search (DFS), given a list of lines and their intersections.
    """

    @classmethod
    def get_components(cls, lines, intersections):
        """
        Finds all connected components in a list of lines.

        Args:
          lines (list): List of line segments (can be any object representing a line).
          intersections (list of lists): Adjacency list where intersections[i] contains
                                         the indices of lines that intersect with line i.

        Returns:
          list of lists: Each sublist contains lines that are part of the same connected component.
        """
        visited = [False] * len(lines)
        components = []
        for i in range(len(lines)):
            if not visited[i]:
                temp = []
                components.append(cls.component_dfs(temp, i, visited, intersections))
        return [lines[indices] for indices in components]

    @classmethod
    def component_dfs(cls, temp, line_index, visited, intersections):
        """
        Recursively performs DFS to find all lines connected to the starting line.

        Args:
            temp (list): List accumulating indices of the current component.
            line_index (int): Index of the current line being explored.
            visited (list): List marking which lines have been visited.
            intersections (list of lists): Adjacency list representing line intersections.

        Returns:
            list: Indices of lines forming one connected component.
        """
        visited[line_index] = True
        temp.append(line_index)
        for i in intersections[line_index]:
            if not visited[i]:
                temp = cls.component_dfs(temp, i, visited, intersections)
        return temp