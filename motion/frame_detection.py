import os
import cv2
import json
import time
import numpy as np

from tqdm import tqdm
from datetime import datetime


# =====================================================
# Configuration
# =====================================================

INPUT_DIR = "processed_videos"
LOG_DIR = "logs"


# Frame difference parameters

DIFF_THRESHOLD = 15

CHANGE_RATIO_THRESHOLD = 0.005

MIN_CONTINUOUS_CHANGE = 2



# =====================================================
# Save JSON log
# =====================================================

def save_detection_log(log_data, video_name):

    os.makedirs(
        LOG_DIR,
        exist_ok=True
    )


    name = os.path.splitext(
        video_name
    )[0]


    log_path = os.path.join(
        LOG_DIR,
        f"{name}.json"
    )


    with open(
        log_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            log_data,
            f,
            indent=4,
            ensure_ascii=False
        )


    print(
        f"Log saved: {log_path}"
    )



# =====================================================
# Load video
# =====================================================

def load_video(video_path):

    cap = cv2.VideoCapture(
        video_path
    )


    if not cap.isOpened():

        raise RuntimeError(
            f"Cannot open {video_path}"
        )


    fps = cap.get(
        cv2.CAP_PROP_FPS
    )


    if fps <= 0:

        fps = 24.0



    frames = []


    while True:

        ret, frame = cap.read()


        if not ret:
            break


        frames.append(frame)



    cap.release()


    return frames, fps




# =====================================================
# Frame Difference Detector
# =====================================================

class FrameDifferenceDetector:


    def __init__(self):

        self.previous_gray = None

        self.continuous_change = 0

        self.triggered = False



    def process(self, frame):


        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )


        # first frame

        if self.previous_gray is None:

            self.previous_gray = gray

            return False, 0.0



        # Gaussian blur

        gray_blur = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )


        prev_blur = cv2.GaussianBlur(
            self.previous_gray,
            (5, 5),
            0
        )


        # Absolute difference

        diff = cv2.absdiff(
            gray_blur,
            prev_blur
        )


        # Threshold

        _, mask = cv2.threshold(
            diff,
            DIFF_THRESHOLD,
            255,
            cv2.THRESH_BINARY
        )



        # Morphological operation

        kernel = np.ones(
            (3, 3),
            np.uint8
        )


        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )



        # Changed pixel ratio

        change_ratio = (
            np.sum(mask > 0)
            /
            mask.size
        )



        changed = (
            change_ratio
            >
            CHANGE_RATIO_THRESHOLD
        )



        if changed:

            self.continuous_change += 1

        else:

            self.continuous_change = 0



        self.previous_gray = gray



        trigger = False


        if (
            self.continuous_change
            >=
            MIN_CONTINUOUS_CHANGE

            and

            not self.triggered
        ):

            trigger = True

            self.triggered = True



        return trigger, change_ratio




# =====================================================
# Process one video
# =====================================================

def process_video(video_path):


    start_time = time.time()


    video_name = os.path.basename(
        video_path
    )


    print("\n" + "="*50)

    print(
        f"Processing: {video_name}"
    )


    frames, fps = load_video(
        video_path
    )


    total_frames = len(frames)

    duration = (
        total_frames / fps
    )



    print(
        f"FPS: {fps:.2f}"
    )

    print(
        f"Frames: {total_frames}"
    )

    print(
        f"Duration: {duration:.2f}s"
    )



    detector = FrameDifferenceDetector()



    trigger_time = None

    trigger_frame = None

    trigger_ratio = None


    max_change_ratio = 0.0



    for idx, frame in enumerate(
        tqdm(
            frames,
            desc="Frame detecting"
        )
    ):


        trigger, ratio = detector.process(
            frame
        )


        max_change_ratio = max(
            max_change_ratio,
            ratio
        )



        if trigger:


            trigger_frame = idx

            trigger_time = (
                idx / fps
            )

            trigger_ratio = ratio



            print(
                "\nEvent Triggered!"
            )

            print(
                f"Frame: {idx}"
            )

            print(
                f"Time: {trigger_time:.3f}s"
            )

            print(
                f"Change ratio: {ratio:.5f}"
            )


            break



    if trigger_time is None:

        print(
            "No event detected."
        )



    processing_time = (
        time.time()
        -
        start_time
    )



    # =================================================
    # Generate JSON log
    # =================================================


    log_data = {


        "video_name":
            video_name,


        "timestamp":
            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),



        "video_info":
        {

            "fps":
                fps,

            "total_frames":
                total_frames,

            "duration_seconds":
                duration

        },


        "detection":
        {

            "triggered":
                trigger_time is not None,


            "trigger_frame":
                trigger_frame,


            "trigger_time_seconds":
                trigger_time,


            "change_ratio":
                trigger_ratio,


            "max_change_ratio":
                max_change_ratio

        },



        "parameters":
        {

            "diff_threshold":
                DIFF_THRESHOLD,


            "change_ratio_threshold":
                CHANGE_RATIO_THRESHOLD,


            "min_continuous_change":
                MIN_CONTINUOUS_CHANGE

        },


        "performance":
        {

            "processing_time_seconds":
                processing_time,


            "real_time_factor":
                duration / processing_time

        }

    }



    save_detection_log(
        log_data,
        video_name
    )




# =====================================================
# Main
# =====================================================

def main():



    videos = sorted(
        [
            f
            for f in os.listdir(INPUT_DIR)

            if f.lower().endswith(
                (
                    ".mp4",
                    ".avi",
                    ".mov"
                )
            )
        ]
    )



    if len(videos) == 0:

        print(
            "No videos found."
        )

        return



    print(
        f"Found {len(videos)} videos."
    )



    for video in videos:


        video_path = os.path.join(
            INPUT_DIR,
            video
        )


        process_video(
            video_path
        )



    print(
        "\nAll videos processed."
    )



if __name__ == "__main__":

    main()