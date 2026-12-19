# Face Recognition with OpenCV (Haar Cascade + Fisherfaces)

A Python project that recognises people from a live webcam feed. One script collects face images for each person, and a second script trains a Fisherfaces model on them and labels every face it sees with a name, or "Unknown".

## Features

- Face detection with the pre-trained Haar cascade frontal face classifier
- Dataset creation: up to 30 cropped, grayscale face images per person
- Fisherfaces model trained at start-up from the images in the `datasets` folder
- Live labels showing the person's name and a distance score (lower means a closer match)
- An "Unknown" label for faces above the distance threshold, and the frame saved as `input.jpg` after about 100 consecutive unknown detections

## How It Works

### 1. Collecting data (`create_data.py`)

1. Creates a folder `datasets/<name>/`, where the name is the `sub_data` variable in the script.
2. Opens the webcam and detects faces with `detectMultiScale` (scale factor 1.3, minimum neighbours 4).
3. Crops each detected face from the grayscale frame, resizes it to 130 x 100 pixels and saves it as `datasets/<name>/<number>.png`.
4. Runs for 30 frames. A frame where no face is detected saves nothing. Press `Esc` to stop early.

### 2. Recognising faces (`face_recognize.py`)

1. **Training:** reads every folder inside `datasets` (the folder name is the person's name), loads the images in grayscale and trains an OpenCV Fisherfaces recogniser (`cv2.face.FisherFaceRecognizer`).
2. Opens the webcam and detects faces with the same Haar cascade (scale factor 1.3, minimum neighbours 5).
3. Crops each face, resizes it to 130 x 100 pixels and asks the model for a prediction.
4. If the distance is below 800, it draws the person's name and the distance on the frame and prints the name. Otherwise it labels the face "Unknown". After more than 100 consecutive unknown detections it prints "Unknown Person" and saves the frame as `input.jpg`.
5. Press `Esc` to quit.

### Settings

| Setting | Value | Where |
|---|---|---|
| Face image size | 130 x 100 pixels | both scripts |
| Images per person | up to 30 | `create_data.py` |
| Detection settings | 1.3 / 4 (collecting), 1.3 / 5 (recognising) | `detectMultiScale` calls |
| Unknown threshold | distance of 800 or more | `face_recognize.py` |
| Unknown counter | more than 100 detections | `face_recognize.py` |

## Requirements

- Python 3
- A webcam
- `opencv-contrib-python` (the `cv2.face` module is part of the contrib package; do not install it together with `opencv-python`)
- `numpy`

## Installation

```bash
git clone https://github.com/muralihari04-afk/Face-Recognition.git
cd Face-Recognition
pip install opencv-contrib-python numpy
```

## Usage

Open a terminal in the project folder (the one containing `haarcascade_frontalface_default.xml`).

1. Open `create_data.py` and change `sub_data = 'Elon'` to the name of the person you are recording.
2. Run `python create_data.py` and look at the camera. Press `Esc` to stop early.
3. Repeat steps 1 and 2 for at least two people. Fisherfaces needs at least two people to train.
4. Run `python face_recognize.py`. It trains first, then shows the live feed with names.

## Responsible Use

Face images are personal data. Only record people who have agreed, and keep the `datasets` folder on your own computer instead of uploading it. A `.gitignore` file with these lines keeps it out of GitHub:

```text
datasets/
input.jpg
__pycache__/
```

## Project Structure

```
.
├── create_data.py                        # Collects face images for one person
├── face_recognize.py                     # Trains the model and recognises faces live
├── haarcascade_frontalface_default.xml   # Pre-trained Haar cascade face detector
├── datasets/                             # Created by create_data.py (not uploaded)
└── README.md
```
## Testing

I tested the recogniser with my own face and with a photo on a phone of a person who was not in the dataset. It showed my name for my face, because I had created a dataset folder under my name, and it labelled the face in the phone photo "Unknown".

## Limitations

- Fisherfaces needs at least two people in the dataset, and it works best with similar lighting, a front-facing pose and the same camera for collecting and recognising.
- Accuracy has not been formally measured. The unknown threshold (800) is a fixed value and may need tuning for your data.
- A frame without a detected face saves no image, so you may end up with fewer than 30 images. If several faces appear in one frame, they overwrite each other's file.
- Haar cascades work best on frontal faces.
- The person's name is set by editing the code, and the scripts do not check that the camera frame was read successfully.
- It is a learning project and not designed as a security system.

## Future Improvements

- Take the person's name as a command-line argument
- Try the LBPH recogniser (included as a commented-out line in `face_recognize.py`) and compare the results
- Measure accuracy on images the model has not seen and tune the threshold
- Save the trained model so it does not retrain every time
- Replace the Haar cascade with a deep-learning face detector
- Add error handling for a missing camera or an empty dataset

## Acknowledgements

`haarcascade_frontalface_default.xml` is the pre-trained frontal face detector from the OpenCV project, created by Rainer Lienhart and released under the Intel License Agreement (the licence text is kept in the file header).

[ADD: list any tutorials, courses or code this project was based on or adapted from, or delete this line if everything else is your own work.]

## Author

**Murali Hariharan**
- GitHub: [muralihari04-afk](https://github.com/muralihari04-afk)
- LinkedIn: [Murali Hariharan](https://www.linkedin.com/in/murali-hariharan-01299b257)
