import os
import cv2
from tqdm import tqdm


# ==========================
# Configuration
# ==========================

INPUT_DIR = "raw_videos"
OUTPUT_DIR = "processed_videos"

STATIC_DURATION = 5   # seconds


# ==========================
# Generate synthetic surveillance video
# ==========================

def generate_video(input_path, output_path):

    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        print(f"Failed to open {input_path}")
        return False


    # Video information

    fps = cap.get(cv2.CAP_PROP_FPS)

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )


    # For abnormal videos with missing fps
    if fps <= 0:
        fps = 24.0


    static_frames = int(
        fps * STATIC_DURATION
    )


    print(
        f"{os.path.basename(input_path)}: "
        f"{fps:.2f} FPS, "
        f"static frames={static_frames}"
    )


    # Video writer

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )


    # ==========================
    # Read first frame
    # ==========================

    ret, first_frame = cap.read()

    if not ret:
        print(
            f"Empty video: {input_path}"
        )
        cap.release()
        return False


    # ==========================
    # Insert initial static stage
    # ==========================

    for _ in range(static_frames):
        writer.write(first_frame)


    # ==========================
    # Write original video
    # ==========================

    last_frame = first_frame

    writer.write(first_frame)


    frame_count = 1

    while True:

        ret, frame = cap.read()

        if not ret:
            break


        writer.write(frame)

        last_frame = frame

        frame_count += 1



    # ==========================
    # Insert ending static stage
    # ==========================

    for _ in range(static_frames):

        writer.write(last_frame)


    cap.release()
    writer.release()


    print(
        f"Generated {output_path}, "
        f"total frames={frame_count + 2*static_frames}"
    )

    return True



# ==========================
# Main
# ==========================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )


    videos = sorted(
        [
            f
            for f in os.listdir(INPUT_DIR)
            if f.lower().endswith(
                (".mp4", ".avi", ".mov")
            )
        ]
    )


    if len(videos) == 0:

        print(
            "No videos found in raw_videos."
        )
        return



    print(
        f"Found {len(videos)} videos."
    )


    for idx, video in enumerate(
        tqdm(videos),
        start=1
    ):

        input_path = os.path.join(
            INPUT_DIR,
            video
        )


        output_name = (
            f"video_{idx:03d}.mp4"
        )


        output_path = os.path.join(
            OUTPUT_DIR,
            output_name
        )


        generate_video(
            input_path,
            output_path
        )


    print(
        "Dataset generation completed."
    )



if __name__ == "__main__":
    main()