#!/usr/bin/env python3
import os
from cv2 import VideoCapture
from output_generator import OutputGenerator
from perspective_transform import PerspectiveTransformer
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="", type=str, help="Path to the input video file")
parser.add_argument("--output", default="", type=str, help=" Directory where the generated video will be saved")


class App:
    """
    Main application class to process a video using perspective transformation
    and generate an output visualization for trajectories.
    """

    @staticmethod
    def run(args: argparse.Namespace):
        """
        Executes the full pipeline: reads video frames, processes them to detect and transform
        trajectories, and outputs a rendered video.

        Args:
            args (argparse.Namespace): Parsed command-line arguments containing:
                - input (str): Path to the input video file.
                - output (str): Directory to save the output video.

        Returns:
            None
        """
        try:
            if os.path.exists(args.input):
                capture = VideoCapture(args.input)
                perspective_transformer = PerspectiveTransformer()
                while capture.isOpened():
                    ret, frame = capture.read()
                    if not ret:
                        break

                    # Process frame
                    perspective_transformer.transform_frame(frame)

                # Get detected trajectories
                trajectories = perspective_transformer.get_trajectories()

                if len(trajectories.keys()) > 1:
                    # Generate output
                    output_filename = os.path.basename(args.input)
                    output_path = os.path.join(args.output, output_filename)
                    OutputGenerator.generate_output(trajectories, output_path)
                else:
                    print("No trajectories found.")
            else:
                print("File does not exist.")

        except Exception as e:
            print(f"An error occurred: {e}Make sure you provide an input video that meets the required criteria.")

def main(args: argparse.Namespace):
    App.run(args)


if __name__ == "__main__":
    main_args = parser.parse_args([] if "__file__" not in globals() else None)
    main(main_args)
