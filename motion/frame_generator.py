import os
import cv2
import json
import time
import numpy as np


from tqdm import tqdm
from collections import deque
from datetime import datetime



# =====================================================
# Configuration
# =====================================================


INPUT_DIR = "processed_videos"

LOG_DIR = "logs"

FRAME_OUTPUT_DIR = "frames"



# -------------------------
# Frame Difference
# -------------------------

DIFF_THRESHOLD = 15

CHANGE_RATIO_THRESHOLD = 0.005

MIN_CONTINUOUS_CHANGE = 2



# -------------------------
# Event Buffer
# -------------------------

# trigger之前保存多少秒

EVENT_BEFORE_SECONDS = 1


# trigger之后继续读取多少秒

EVENT_AFTER_SECONDS = 5



# -------------------------
# Key Frame Sampling
# -------------------------

# 一个事件最终采样多少张图片

NUM_KEY_FRAMES = 4




# =====================================================
# Utils
# =====================================================


def ensure_dirs():

    os.makedirs(
        LOG_DIR,
        exist_ok=True
    )


    os.makedirs(
        FRAME_OUTPUT_DIR,
        exist_ok=True
    )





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


        if self.previous_gray is None:

            self.previous_gray = gray

            return False, 0.0



        gray_blur = cv2.GaussianBlur(
            gray,
            (5,5),
            0
        )


        prev_blur = cv2.GaussianBlur(
            self.previous_gray,
            (5,5),
            0
        )


        diff = cv2.absdiff(
            gray_blur,
            prev_blur
        )


        _, mask = cv2.threshold(
            diff,
            DIFF_THRESHOLD,
            255,
            cv2.THRESH_BINARY
        )


        kernel = np.ones(
            (3,3),
            np.uint8
        )


        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )


        change_ratio = (
            np.sum(mask > 0)
            /
            mask.size
        )


        changed = (
            change_ratio >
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
# Key Frame Sampling
# =====================================================


def sample_keyframes(
        frames,
        num_samples
):


    total = len(frames)


    if total <= num_samples:

        return frames



    indices = np.linspace(
        0,
        total-1,
        num_samples,
        dtype=int
    )


    sampled = [
        frames[i]
        for i in indices
    ]


    return sampled





# =====================================================
# Save sampled frames
# =====================================================


def save_frames(
        frames,
        video_name
):


    name = os.path.splitext(
        video_name
    )[0]


    output_dir = os.path.join(
        FRAME_OUTPUT_DIR,
        name
    )


    os.makedirs(
        output_dir,
        exist_ok=True
    )


    for idx, frame in enumerate(frames):


        path = os.path.join(
            output_dir,
            f"frame_{idx:03d}.jpg"
        )


        cv2.imwrite(
            path,
            frame
        )


    return output_dir




# =====================================================
# Process Video
# =====================================================


def process_video(video_path):


    start_time = time.time()


    video_name = os.path.basename(
        video_path
    )


    print("\n")
    print("="*60)

    print(
        "Processing:",
        video_name
    )



    cap = cv2.VideoCapture(
        video_path
    )


    fps = cap.get(
        cv2.CAP_PROP_FPS
    )


    if fps <= 0:

        fps = 24



    buffer_size = int(
        fps *
        EVENT_BEFORE_SECONDS
    )


    future_frames_needed = int(
        fps *
        EVENT_AFTER_SECONDS
    )



    frame_buffer = deque(
        maxlen=buffer_size
    )



    detector = FrameDifferenceDetector()



    event_frames = []

    triggered = False


    trigger_frame = None

    trigger_time = None



    frame_index = 0


    max_ratio = 0



    after_counter = 0



    while True:


        ret, frame = cap.read()


        if not ret:

            break



        ratio = 0



        # ----------------------
        # Detection
        # ----------------------

        trigger, ratio = detector.process(
            frame
        )


        max_ratio = max(
            max_ratio,
            ratio
        )



        if not triggered:


            frame_buffer.append(
                frame.copy()
            )



            if trigger:


                triggered = True


                trigger_frame = frame_index

                trigger_time = (
                    frame_index / fps
                )


                print(
                    "Trigger:",
                    trigger_time,
                    "seconds"
                )



                event_frames.extend(
                    list(frame_buffer)
                )



        else:


            event_frames.append(
                frame.copy()
            )


            after_counter += 1



            if after_counter >= future_frames_needed:

                break



        frame_index += 1



    cap.release()



    if not triggered:

        print(
            "No event detected"
        )


        return



    # ----------------------
    # Sampling
    # ----------------------


    keyframes = sample_keyframes(
        event_frames,
        NUM_KEY_FRAMES
    )


    frame_dir = save_frames(
        keyframes,
        video_name
    )


    print(
        f"Event frames: {len(event_frames)}"
    )

    print(
        f"Sampled frames: {len(keyframes)}"
    )


    print(
        "Saved:",
        frame_dir
    )



    # ----------------------
    # Log
    # ----------------------


    log = {


        "video_name":
            video_name,


        "trigger_time":
            trigger_time,


        "trigger_frame":
            trigger_frame,


        "event_frames":
            len(event_frames),


        "sampled_frames":
            NUM_KEY_FRAMES,


        "fps":
            fps,


        "max_change_ratio":
            max_ratio,


        "parameters":
        {

            "before_seconds":
                EVENT_BEFORE_SECONDS,


            "after_seconds":
                EVENT_AFTER_SECONDS,


            "num_keyframes":
                NUM_KEY_FRAMES,


            "diff_threshold":
                DIFF_THRESHOLD,


            "change_ratio_threshold":
                CHANGE_RATIO_THRESHOLD,


            "min_continuous_change":
                MIN_CONTINUOUS_CHANGE
        },


        "processing_time":
            time.time()-start_time

    }



    log_path = os.path.join(
        LOG_DIR,
        video_name.replace(
            ".mp4",
            ".json"
        )
    )


    with open(
        log_path,
        "w",
        encoding="utf-8"
    ) as f:


        json.dump(
            log,
            f,
            indent=4,
            ensure_ascii=False
        )



# =====================================================
# Main
# =====================================================


def main():


    ensure_dirs()



    videos = sorted(
        [
            f
            for f in os.listdir(INPUT_DIR)

            if f.endswith(".mp4")
        ]
    )


    print(
        "Found videos:",
        len(videos)
    )



    for video in videos:


        process_video(
            os.path.join(
                INPUT_DIR,
                video
            )
        )



if __name__ == "__main__":

    main()