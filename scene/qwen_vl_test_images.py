import os
import json
import time
import re
from pathlib import Path

import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor


#########################################################
# Configuration
#########################################################

MODEL_PATH = "Qwen/Qwen2.5-VL-7B-Instruct"
IMAGE_DIR = "./images"
OUTPUT_DIR = "./image_outputs"

MAX_NEW_TOKENS = 512

#########################################################
# System Prompt
#########################################################

SYSTEM_PROMPT = r"""
You are an expert in household environmental risk assessment for elderly safety.

Your task is to analyze ONE image or ONE video frame and identify visible environmental hazards.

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
Identify only environmental hazards that are visually observable in the image or video frame.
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
    "severity": 1,
    "confidence": 0.95,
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
     "severity":1,
     "confidence":0.95,
     "reason":""
   }
 ],
}
"""

#########################################################
# User Prompt
#########################################################

USER_PROMPT = r"""
Analyze the provided image according to the predefined household environmental risk categories.

Requirements:
- Detect every visible environmental hazard.
- Ignore invisible or speculative risks.
- Assign each hazard to one predefined risk category and subtype.
- Locate every hazard using the 3×3 grid.
- Estimate severity and confidence.
- Return ONLY one JSON object following the predefined schema.
"""

#########################################################
# Load model
#########################################################

print("=" * 60)
print("Loading model...")
print("=" * 60)

load_begin = time.time()

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="balanced"
)

processor = AutoProcessor.from_pretrained(MODEL_PATH)

print(f"Model loaded in {time.time()-load_begin:.2f} seconds\n")

#########################################################
# Prepare folders
#########################################################

os.makedirs(OUTPUT_DIR, exist_ok=True)

image_paths = []

for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
    image_paths.extend(Path(IMAGE_DIR).glob(ext))

image_paths = sorted(image_paths)

print(f"Found {len(image_paths)} images.\n")

#########################################################
# Statistics
#########################################################

total_time = 0

success = 0

failed = 0

#########################################################
# Start testing
#########################################################

overall_begin = time.time()

for idx, image_path in enumerate(image_paths):

    print("=" * 60)
    print(f"[{idx+1}/{len(image_paths)}]")
    print(image_path.name)

    image = Image.open(image_path).convert("RGB")

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image
                },
                {
                    "type": "text",
                    "text": USER_PROMPT
                }
            ]
        }
    ]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt"
    ).to(model.device)

    start = time.time()

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False
    )

    # =====================================================
    # 只保留模型新生成的token（去掉system+user prompt）
    # =====================================================
    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]

    inference_time = time.time() - start

    total_time += inference_time

    output = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]

    raw_path = os.path.join(
        OUTPUT_DIR,
        image_path.stem + "_raw.txt"
    )

    with open(raw_path, "w", encoding="utf-8") as f:
        f.write(output)

    ####################################################
    # Try parsing JSON
    ####################################################

    try:

        # 去掉 Markdown
        cleaned = output.strip()

        cleaned = cleaned.replace("```json", "")
        cleaned = cleaned.replace("```", "")
        cleaned = cleaned.strip()

    # 提取 JSON
        match = re.search(
            r"\{.*\}",
            cleaned,
            flags=re.DOTALL
        )

        if match is None:
            raise ValueError("No JSON object found.")

        json_str = match.group(0)

        result = json.loads(json_str)

        success += 1

        save_path = os.path.join(
            OUTPUT_DIR,
            image_path.stem + ".json"
        )

        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(
                result,
                f,
                indent=4,
                ensure_ascii=False
            )

        status = "SUCCESS"

    except Exception as e:

        failed += 1

        status = "FAILED"

        print(f"\nJSON Parse Error:")
        print(e)

    avg_time = total_time / (idx + 1)

    print(f"Status        : {status}")
    print(f"Inference     : {inference_time:.2f} s")
    print(f"Average       : {avg_time:.2f} s")
    print(f"Success       : {success}")
    print(f"Failed        : {failed}")

overall_time = time.time() - overall_begin

#########################################################
# Summary
#########################################################

summary = {
    "total_images": len(image_paths),
    "success": success,
    "failed": failed,
    "total_time": overall_time,
    "average_time_per_image": total_time / len(image_paths)
}

print("\n")
print("=" * 60)
print("Finished.")
print("=" * 60)

print(f"Total Images : {len(image_paths)}")
print(f"Success      : {success}")
print(f"Failed       : {failed}")
print(f"Total Time   : {overall_time:.2f} s")
print(f"Average Time : {total_time/len(image_paths):.2f} s")