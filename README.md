# User Manual

This chapter provides instructions for setting up and running the floorball top-down view generating application.  
The application is a Python-based console program designed to process input floorball videos, analyze all necessary components for output generation, and output the resulting video into a specified directory.

## Prerequisites

Before running the application, ensure that your system meets the following requirements:

- Python 3.9 or newer installed
- Git (optional, for code download)

## Installation

To set up the application, follow these steps:

### Download the code

Clone or download the source code from the repository:

```bash
git clone https://github.com/samueljanco/floorball_perspecive_transform
cd floorball_perspecive_transform
```

Alternatively, download the ZIP file and extract it.

### Install Dependencies

Ensure you have `pip` installed, then run:

```bash
pip install -r requirements.txt
```

This will install all required packages, including OpenCV, NumPy, and PyTorch.

## Running the Application

Once installed, the application can be executed from the command line. It requires two command-line arguments:

- `--input`: Path to the input video file.
- `--output`: Directory where the generated video will be saved.

### Usage Example

```bash
python main.py --input=data/game_clip.mp4 --output=data/outputs/
```

This command will:

- Load the `game_clip.mp4` video.
- Run court analysis, player and ball detection on every frame.
- Render the visualization.
- Save the rendered video into the `data/outputs/` directory.

## Output

After execution, the output directory will contain a video rendered from the input clip, presenting the scene from a top-down perspective.

- The players and ball will be represented as color-coded circles.
- The players are either **red** or **blue**.
- The goalkeepers are **black**.
- The ball is represented by a **white** circle.

You can visualize the output using any standard video player.
