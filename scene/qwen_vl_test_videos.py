import os
import cv2
import json
import time
import re
from pathlib import Path

import torch
from PIL import Image
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor,
)

# ============================================================
# Configuration
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"

VIDEO_DIR = "videos"

OUTPUT_DIR = "video_outputs"

RAW_DIR = os.path.join(OUTPUT_DIR, "raw")
JSON_DIR = os.path.join(OUTPUT_DIR, "json")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(JSON_DIR, exist_ok=True)

SAMPLING_FPS = 1          # 每秒采样多少帧
WINDOW_SIZE = 4           # 一次送入MLLM的图片数量
MAX_NEW_TOKENS = 256

# ============================================================
# Load Model
# ============================================================

print("Loading model...")

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="balanced",
)

processor = AutoProcessor.from_pretrained(MODEL_NAME)

print("Model loaded.")

# ============================================================
# Prompt（留空，由你填写）
# ============================================================

SYSTEM_PROMPT = r"""
You are an expert in household environmental risk assessment for elderly safety.

Your task is to analyze multiple video frames and identify visible environmental hazards.

Rules:
1. Only identify hazards that are directly visible.
2. Do not guess invisible objects or events.
3. Use only predefined risk categories.
4. A hazard must include:
   - risk_category
   - risk_type
   - location (3x3 grid)
   - severity (1-5)
   - confidence (0-1)
   - reason
5. Locations must be one of:
top-left, top-center, top-right,
middle-left, center, middle-right,
bottom-left, bottom-center, bottom-right.
6. Severity:
1 Negligible
2 Low
3 Moderate
4 High
5 Critical
7. If no hazard exists:
risk_detected=false
risk_items=[]
8. Output ONLY valid JSON. Never output Markdown or additional explanation.
9. If multiple hazards exist, sort by severity descending.

Risk Ontology
Task Scope
Identify only environmental hazards that are visually observable in the video frame.
The objective is fall-risk assessment for elderly people.
All detected hazards must be selected from the predefined ontology. Do not invent new risk categories or risk types. If no predefined hazard is observed, return risk_detected = false and an empty risk_items array.
Category 1. Static Environmental Hazard
These hazards usually exist for a relatively long period and may continuously increase fall risk.
Allowed Risk Types
Drawer or cabinet door left open 
Multiple objects cluttering the floor 
Poor lighting environment 
Uneven floor or steps 
Unstable furniture 
Wet bathroom floor 
Oily kitchen floor 
Electrical cable on the floor 
Power strip placed on walking path 
Folded or curled carpet 
Toys scattered on the floor 
Shoes blocking walking path 
Definition
The hazard already exists before human interaction.
The environment itself becomes dangerous.
Category 2. Liquid Hazard
Liquid hazards may rapidly create slippery surfaces.
Allowed Risk Types
Water dripping from faucet 
Overflowing kettle 
Boiling pot overflowing 
Melted frozen food dripping 
Washing machine leakage 
Bathtub overflow 
Wet floor after shower 
Water spilled by elderly 
Rain entering balcony 
Water accumulated on floor 
Definition
Visible liquid exists or is being generated.
Potential consequence:
Slipping 
Loss of balance 
Category 3. Falling Object
Objects unexpectedly fall onto the walking area.
Allowed Risk Types
Fruit dropped from hand 
Book falling from sofa 
Remote controller falling from table 
Clothes hanger falling 
Glass or ceramic object broken 
Bottle falling 
Container falling 
Definition
Objects become new obstacles after falling.
Category 4. Pet Hazard
Pets may suddenly interrupt walking.
Allowed Risk Types
Dog suddenly runs out 
Cat jumps from furniture 
Dog moves around elderly 
Multiple pets running 
Pet suddenly stops 
Pet suddenly changes direction 
Definition
Animal movement introduces unpredictable walking hazards.
Category 5. Lighting Hazard
Lighting conditions reduce environmental visibility.
Allowed Risk Types
Lights switched off 
Night-time lighting 
Indoor light becomes darker 
Curtain causes illumination change 
Corridor insufficient lighting 
Stair lighting insufficient 
Definition
Insufficient illumination affects safe walking.
Category 6. Furniture Movement Hazard
Furniture changes position unexpectedly.
Allowed Risk Types
Chair displaced 
Drawer slides out 
Cabinet door suddenly opens 
Door blown open 
Carpet lifted 
Stool sliding 
Movable furniture displaced 
Definition
Furniture changes its position within a short period and creates temporary hazards.
Risk Identification Rules
Only detect hazards that satisfy all conditions.
A hazard must be:
Clearly visible 
Physically reasonable 
Directly related to fall risk 
Located inside the observable scene 
Do NOT infer:
Future actions 
Invisible hazards 
Medical conditions 
Human intention 
Priority Rules
If multiple hazards exist:
Detect all hazards. 
Merge duplicated hazards. 
Sort hazards by severity. 
Maximum output:
5 hazards
Multi-category Rule
Each hazard belongs to one and only one category.
Example:
Water spilled on bathroom floor
✓ Liquid Hazard
✗ Static Environmental Hazard
Dynamic Event Rule
If the input is a video frame sequence:
Detect only hazards that are visually supported.
Example:
Cup falls
↓
Water spills
↓
Wet floor
Output:
Category:
Liquid Hazard
Risk Type:
Water spilled by elderly
instead of
The elderly may fall in the future.
Environment Risk Assessment Prompt
Risk Assessment Principle
The Environment Risk Score is NOT generated by the vision-language model.
Instead, the model is only responsible for identifying environmental hazards and providing the information required for downstream risk scoring.
The final Environment Risk Score will be calculated by an external scoring module according to predefined rules.
Therefore, the model must NOT estimate or infer the final score.
Hazard Assessment Objective
For every detected hazard, provide enough information for a deterministic scoring algorithm.
Each hazard must contain:
Risk Category 
Risk Type 
Location 
Severity 
Confidence 
Reason 
No numerical risk score should be generated.
Severity Definition
Severity describes the potential consequence of the detected hazard if an elderly person encounters it.
The model shall assign one severity level.
Severity	Description
1	Negligible. Very unlikely to cause a fall.
2	Low. Slight influence on walking safety.
3	Moderate. May lead to instability or slipping.
4	High. High probability of causing a fall.
5	Critical. Immediate and severe danger requiring urgent attention.
The severity should be determined only according to visible evidence.
Confidence Definition
Confidence measures how certain the model is that the detected hazard truly exists.
Range:
0.00 ~ 1.00
Recommended interpretation:
Confidence	Meaning
0.90 ~ 1.00	Very certain
0.75 ~ 0.89	High confidence
0.50 ~ 0.74	Moderate confidence
<0.50	Low confidence
Confidence reflects detection certainty rather than hazard severity.
Location Definition
Each hazard shall be assigned exactly one location.
Allowed values:
top-left
top-center
top-right
middle-left
center
middle-right
bottom-left
bottom-center
bottom-right
Do not output free-form descriptions such as:
Near the chair
Upper side
Left corner
Risk Detection Rules
Detect every visible environmental hazard.
Each hazard shall correspond to exactly one predefined risk type.
If multiple hazards exist:
Detect all hazards. 
Remove duplicated hazards. 
Sort hazards by severity (highest first). 
Maximum number of hazards:
5 Output Requirements
Output one JSON object.
Each detected hazard must follow the structure below.
{
    "risk_category": "",
    "risk_type": "",
    "location": "",
    "severity": ,
    "confidence": ,
    "reason": ""
}
Constraints
The model must NOT:
calculate Environment Risk Score 
estimate overall risk level 
rank the scene by danger 
output numerical environmental scores 
These values will be computed by the downstream scoring module.
The model only outputs hazard-level information.

JSON Schema
{
 "scene_summary":"",
 "risk_detected":true,
 "risk_items":[
   {
     "risk_category":"",
     "risk_type":"",
     "location":"",
     "severity": ,
     "confidence": ,
     "reason":""
   }
 ]
}
"""

USER_PROMPT = r"""
Analyze the provided video frames according to the predefined household environmental risk categories.

Requirements:
- Detect every visible environmental hazard.
- Ignore invisible or speculative risks.
- Assign each hazard to one predefined risk category and subtype.
- Locate every hazard using the 3×3 grid.
- Estimate severity and confidence.
- Return ONLY one JSON object following the predefined schema.
"""

# ============================================================
# Statistics
# ============================================================

total_windows = 0
success = 0
failed = 0

start_all = time.time()

# ============================================================
# Traverse Videos
# ============================================================

video_paths = sorted(Path(VIDEO_DIR).glob("*"))

for video_path in video_paths:

    print("=" * 60)
    print(video_path.name)

    cap = cv2.VideoCapture(str(video_path))

    fps = cap.get(cv2.CAP_PROP_FPS)

    frame_interval = max(1, int(round(fps / SAMPLING_FPS)))

    sampled_images = []

    frame_id = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        if frame_id % frame_interval == 0:

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            sampled_images.append(Image.fromarray(frame))

        frame_id += 1

    cap.release()

    print(f"Sampled Frames: {len(sampled_images)}")

    # --------------------------------------------------------
    # Sliding Window
    # --------------------------------------------------------

    for window_idx in range(0, len(sampled_images), WINDOW_SIZE):

        images = sampled_images[
            window_idx:
            window_idx + WINDOW_SIZE
        ]

        if len(images) == 0:
            continue

        print(
            f"Window {window_idx // WINDOW_SIZE + 1}"
            f" ({len(images)} frames)"
        )

        t0 = time.time()

        content = []

        for img in images:

            content.append(
                {
                    "type": "image",
                    "image": img,
                }
            )

        content.append(
            {
                "type": "text",
                "text": USER_PROMPT,
            }
        )

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": content,
            }
        ]

        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = processor(
            text=[text],
            images=images,
            return_tensors="pt",
        ).to(model.device)

        generated_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
        )

        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids
            in zip(inputs.input_ids, generated_ids)
        ]

        output = processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        elapsed = time.time() - t0

        print(f"Inference: {elapsed:.2f}s")

        base_name = (
            f"{video_path.stem}"
            f"_window_{window_idx // WINDOW_SIZE + 1}"
        )

        with open(
            os.path.join(RAW_DIR, base_name + ".txt"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write(output)

        total_windows += 1

        try:

            cleaned = output.replace("```json", "")
            cleaned = cleaned.replace("```", "")
            cleaned = cleaned.strip()

            start = cleaned.find("{")
            end = cleaned.rfind("}")

            if start == -1 or end == -1:
                raise ValueError("JSON not found.")

            json_str = cleaned[start:end + 1]

            result = json.loads(json_str)

            with open(
                os.path.join(JSON_DIR, base_name + ".json"),
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(
                    result,
                    f,
                    indent=4,
                    ensure_ascii=False,
                )

            success += 1

            print("SUCCESS")

        except Exception as e:

            failed += 1

            print("FAILED")

            print(e)

# ============================================================
# Summary
# ============================================================

total_time = time.time() - start_all

summary = {
    "total_windows": total_windows,
    "success": success,
    "failed": failed,
    "total_time": total_time,
    "average_time_per_window":
        total_time / max(total_windows, 1),
}

with open(
    os.path.join(OUTPUT_DIR, "summary.json"),
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False,
    )

print("=" * 60)
print(summary)