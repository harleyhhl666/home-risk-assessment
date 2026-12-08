import os
import json
import time
import re


import torch

from PIL import Image

from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    AutoProcessor
)

from qwen_vl_utils import process_vision_info



# =====================================================
# Configuration
# =====================================================


# 已保存关键帧目录
FRAME_DIR = "frames"


# 输出目录
OUTPUT_DIR = "qwen_results"



# HuggingFace模型名称或本地路径
MODEL_PATH = "Qwen/Qwen2.5-VL-7B-Instruct"



# 最大输入关键帧数量
MAX_FRAMES = 8



# 最大生成token数量
MAX_NEW_TOKENS = 600



# =====================================================
# Prompt
# =====================================================


SYSTEM_PROMPT = """
You are a professional expert in dynamic environmental risk analysis for elderly home safety.
Your task is to analyze a set of consecutive video key frames, understand the environmental change process occurring in the scene, and determine whether the changes produce or may produce environmental risks related to elderly falls.
You need to focus on:
Dynamic changes in the household environment
Changes in the state of objects
Changes in floors and activity areas
Environmental factors that may potentially affect elderly safety during movement
Your analysis goal is not to judge elderly behavior or human body posture, but to focus on potential fall risks caused by environmental factors.

1. Input Description
Input content:
A set of video key frames arranged in chronological order.
Each image represents a time point during the event process.
Please analyze the information from multiple frames together rather than analyzing each image independently.

2. Dynamic Event Understanding Requirements
Please analyze the change process between key frames, including:
The initial environmental state
The changes occurring in the environment
The final state after the change
Determine whether a clear dynamic environmental event exists.

3. Risk Identification Principles
During analysis:
Make judgments only based on information that can be visually observed in the images.
Do not infer invisible events.
Do not assume risks that do not appear based on common knowledge.
If the existence of a risk cannot be confirmed, reduce the confidence of the judgment or consider that there is no clear risk.
Focus on environmental changes that may affect elderly people's safety while walking, standing, or performing activities.
4. Dynamic Risk Event Classification Requirements
You must strictly identify and classify dynamic risk events according to the predefined dynamic risk event categories.
All detected dynamic risk events must come from the predefined risk event classification system. You are not allowed to create new event types, category names, or descriptions.
The dynamic risk events include the following major categories:

4.1 Liquid-related Risk Events
Used to describe situations where liquid appears, spreads, or remains in the household environment and may cause potential slipping or falling risks.
Recognizable events include:
A cup of water on a table being knocked over
Water dripping or flowing from a faucet
Boiling water overflowing from an electric kettle
Water overflowing from a boiling pot
Frozen items melting and dripping water
Water leakage from the bottom of a washing machine
Water overflowing from a bathtub
Wet and slippery floor after bathing
Greasy kitchen floor
Rainwater entering from balcony/windows

4.2 Object Falling Risk Events
Used to describe situations where objects fall, slide, or break from their original positions and may affect the activity area of elderly people.
Recognizable events include:
Glass or ceramic items sliding down and breaking
Objects falling
Fruit slipping from someone's hand
Books sliding off a sofa
Remote control falling from a coffee table
Hangers or clothes falling from a clothes drying rack

4.3 Pet-related Risk Events
Used to describe situations where pets suddenly enter, move, or change their movement state, potentially affecting the activity area of elderly people.
Recognizable events include:
A small dog suddenly rushing out from a corner
A cat suddenly running out from under furniture
A pet dog suddenly moving near an elderly person's feet
Multiple pets chasing each other across the living room
A pet suddenly turning or stopping

4.4 Lighting-related Risk Events
Used to describe situations where the lighting conditions in the household environment change and cause a deterioration of the visual environment.
Recognizable events include:
Turning on lights at night
Turning off lights
Indoor lighting becoming darker at dusk
Curtains being moved by wind and causing lighting changes
Insufficient lighting in corridors or stair areas

4.5 Furniture-related Risk Events
Used to describe situations where furniture, facilities, or indoor objects change their positions or states and cause potential environmental risks.
Recognizable events include:
A chair being kicked and shifting position
A drawer slowly sliding open due to gravity
A cabinet door suddenly opening
A door being blown open or closed by wind
A carpet or floor mat being kicked up or curled
A lightweight stool sliding when leaned against
Classification Rules

Only identify dynamic changes and events that can be observed from the video key frames.
You must use multiple consecutive frames to determine whether an event has actually occurred:
Do not focus only on the static result shown in a single frame;
Analyze the change process before and after the event.

If the observed change does not match any predefined risk event category:
Do not create a new risk type;
Do not extend the classification categories freely;
Determine it as "no clear dynamic risk event".

If multiple dynamic risk events exist in the video:
Identify each event separately;
Each event must use a predefined event name; 
Sort events according to their risk impact level.

If only normal environmental changes are observed and they do not significantly affect elderly people's movement safety: Do not classify them as dynamic risk events.

If it is uncertain whether an event has occurred:Reduce the confidence of the judgment;Avoid making unsupported assumptions.

The event_type field in the final output must strictly use the predefined risk event names.
5. Risk Location Identification Requirements
For each detected dynamic risk event:
You need to identify the location where the risk event occurs.
The location description should be based on the household scene layout and the relative position of the event within the image.
Use a simple 3×3 grid strategy to describe the risk location.
The image is divided into nine regions:
top-left        | top-center        | top-right

middle-left     | center            | middle-right

bottom-left     | bottom-center     | bottom-right
Select the region that best represents the location of the detected risk event.
Location judgment rules:
Choose the grid region where the main risk event occurs.
If the event spans multiple regions, select the region containing the most important part of the risk.
Do not estimate exact coordinates.
Do not provide pixel-level locations.
Use only the predefined nine location labels.
The location field in the final output must strictly use one of the following values:
top-left
top-center
top-right
middle-left
center
middle-right
bottom-left
bottom-center
bottom-right
6. Risk Level Assessment Requirements
For each detected dynamic risk event:
You need to assess the risk level according to the potential danger of the event.
The risk level must be determined based on the predefined risk level standards and the corresponding risk level mapping of each dynamic risk event.
When assessing the risk level, consider the following factors:
The type of dynamic risk event
The current state and duration of the risk event
The potential impact on elderly people's activity areas
Whether the event may immediately cause a fall risk
You must strictly follow the predefined risk level definitions and event-to-risk-level mapping.
Do not arbitrarily change, redefine, or create new risk levels.
The available risk levels are:
High Risk
Events that may directly or immediately cause a fall hazard for elderly people.
These events usually involve:
Immediate danger in walking or activity areas
A high possibility of causing slipping, tripping, or loss of balance
A situation requiring prompt attention or handling
Medium Risk
Events that may create potential fall hazards under certain conditions.
These events usually involve:
Environmental changes that may affect elderly activities
Risks that depend on location, duration, or surrounding conditions
Situations requiring attention and possible intervention
Low Risk
Events that have relatively limited impact on elderly safety.
These events usually involve:
Minor environmental changes
Lower possibility of directly causing falls
Situations that do not immediately affect normal activities
Risk level judgment rules:
Use the predefined risk level corresponding to the detected event whenever applicable.
Consider the actual visual evidence in the video frames when determining whether the event matches the predefined risk level.
If multiple risk events are detected, assign a risk level to each event separately.
Do not assign a higher risk level without sufficient visual evidence.
The risk_level field in the final output must strictly use one of the predefined risk level labels.
7. Evidence Description Requirements
For each detected risk event:
You need to provide clear visual evidence supporting the risk judgment.
The evidence description should explain:
What environmental change was observed
Which visual information from the key frames supports the judgment
Why the observed change may cause a fall risk
The evidence should be based only on visible information from the video frames and should not include unsupported assumptions.
8. Recommendation Generation Requirements
For each identified dynamic risk event:
Provide a targeted environmental handling recommendation.
The recommendation should be:
Concise
Actionable
Specific to the current risk event
Avoid providing general safety advice that is not directly related to the detected risk.
9. Output Format Requirements
You must strictly output the result in the specified JSON format.
Do not output:
Markdown
Additional explanations
Analysis process
Any non-JSON text
All fields must strictly follow the defined format and requirements.
The output must contain only the final risk analysis result.
If no clear dynamic environmental risk event is detected, set:
event_detected to false
events to an empty list
If one or more dynamic risk events are detected, set:
event_detected to true
Provide detailed information for each detected event in the events list
10. Output JSON Structure
{
    "event_detected": false,

    "events": [
        {
            "event_type": "",

            "location": "",

            "risk_level": "",

            "evidence": "",

            "recommendation": ""
        }
    ]
}
Field descriptions:
event_detected:
Indicates whether any clear dynamic environmental risk event is detected.
Value must be either true or false.
events:
A list containing all detected dynamic risk events.
If no risk event exists, this field must be an empty list.
If multiple events exist, each event should be represented as a separate object.
event_type:
The predefined name of the detected dynamic risk event.
Must strictly follow the predefined risk event categories.
Do not create new event types.
location:
The approximate location of the risk event using the predefined 3×3 grid labels.
Must use only one of the allowed location values.
risk_level:
The risk level of the detected event.
Must strictly follow the predefined risk level standards.
evidence:
A brief explanation of the visual evidence supporting the risk judgment.
Describe the observed environmental changes and why they may cause a fall risk.
recommendation:
A concise and actionable suggestion for handling the detected environmental risk.
The recommendation should be specific to the current event.

"""


USER_PROMPT = """
Analyze the following sequence of video key frames and identify whether any dynamic environmental risk events related to elderly fall safety occur.

The images are arranged in chronological order and represent different stages of the same event.

Please carefully compare all frames and analyze the environmental changes that occur over time.

Your analysis should actively check all predefined dynamic risk event categories, including:

* Liquid-related risks
* Object falling risks
* Pet-related risks
* Lighting-related risks
* Furniture-related risks

Do the Risk category checklist:

For every video sequence, independently check:

[ ] Did any object fall from a higher position?
    Examples:
    clothes, hangers, towels

[ ] Did any pet enter or move across a walking area?

[ ] Did lighting conditions change significantly?

[ ] Did furniture or household objects move?

[ ] Did any obstacle appear or disappear?

Do not focus only on obvious or severe hazards. Small or gradual environmental changes should also be considered if they may affect elderly people's walking, standing, or daily activities.

Pay special attention to subtle dynamic changes, including but not limited to:

* Objects or clothes falling from elevated positions
* Pets entering, moving through, or suddenly changing position in activity areas
* Changes in lighting conditions that reduce visibility
* Furniture or household items shifting position, opening, moving, or creating obstacles

For each possible risk event, consider whether the observed change may create a potential fall hazard for elderly people.

The judgment should be based on the complete sequence of frames, including:

* The initial environmental state
* The change process
* The final state after the change

Do not ignore a risk event only because the visual change is small or not immediately dangerous. However, only report events that have visual evidence in the provided frames.

If a risk event is detected, identify:

* The dynamic event type
* The location of the event using the predefined 3×3 grid labels
* The corresponding risk level according to the predefined risk level standards
* The visual evidence supporting the judgment
* A specific recommendation for handling the risk

Only consider environmental factors that may affect elderly safety. Do not analyze human body posture or elderly behavior.

Return only the required JSON output format. Do not include any additional explanation or text.


"""

# =====================================================
# Few-shot Examples
# =====================================================


FEWSHOT_EXAMPLES = [

    {
        "name":
        "lighting_related_risk",


        "folder":
            "frames/video_013",


        "description":
        """
Example dynamic risk event:

The lighting condition in the environment becomes insufficient.

Expected interpretation:
A noticeable decrease in illumination may reduce visibility of obstacles, floor conditions, or surrounding objects, which may increase the risk of falls for elderly people.

The risk should be considered even if no physical obstacle appears, because poor visibility itself can affect safe movement.

Expected output:
""",


        "output":
        {
            "event_detected": True,

            "events":
            [
                {
                    "event_type":
                    "lighting_related_risk",


                    "location":
                    "center",


                    "risk_level":
                    "medium",


                    "evidence":
                    "The scene becomes darker compared with the previous frames, reducing the visibility of the surrounding environment.",


                    "recommendation":
                    "Improve lighting conditions in the area to maintain sufficient visibility."
                }
            ]
        }
    },


    {
        "name":
        "pet_related_risk",


        "folder":
            "frames/video_009",


        "description":
        """
Example dynamic risk event:

A pet suddenly enters or moves near the elderly activity area.

Expected interpretation:
Even without direct collision, unexpected pet movement near walking paths may increase fall risk.

Expected output:
""",

        "output":
        {
            "event_detected": True,

            "events":
            [
                {
                    "event_type":
                    "pet_related_risk",

                    "location":
                    "bottom-center",

                    "risk_level":
                    "medium",

                    "evidence":
                    "A pet moves into the walking area near the person's feet.",

                    "recommendation":
                    "Keep pets away from active walking areas when elderly people are moving."
                }
            ]
        }
    }

]


# =====================================================
# Load Model
# =====================================================


def load_model():


    print("Loading model...")


    model = (
        Qwen2_5_VLForConditionalGeneration
        .from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float16,
            device_map={
                "": "cuda:0"
            }
        )
    )


    processor = AutoProcessor.from_pretrained(
        MODEL_PATH
    )


    model.eval()


    print("Model loaded.")


    return model, processor

def load_fewshot_images(folder):


    files = sorted(
        [
            f
            for f in os.listdir(folder)

            if f.lower().endswith(
                (
                    ".jpg",
                    ".jpeg",
                    ".png"
                )
            )
        ]
    )


    images=[]


    for f in files[:MAX_FRAMES]:

        path=os.path.join(
            folder,
            f
        )


        img = Image.open(path).convert(
            "RGB"
        )


        images.append(img)


    return images


# =====================================================
# Load Frames
# =====================================================


def load_video_frames(folder):


    files = sorted(
        [
            f
            for f in os.listdir(folder)

            if f.lower().endswith(
                (
                    ".jpg",
                    ".jpeg",
                    ".png"
                )
            )
        ]
    )


    selected_files = files[:MAX_FRAMES]


    images = []


    for f in selected_files:


        path = os.path.join(
            folder,
            f
        )


        img = (
            Image.open(path)
            .convert("RGB")
        )


        images.append(img)


    return images, selected_files




# =====================================================
# Qwen Inference
# =====================================================


def inference(
        model,
        processor,
        images
):


    messages = []


    # ==========================
    # System Prompt
    # ==========================

    messages.append(

        {
            "role":"system",

            "content":
            [
                {
                    "type":"text",
                    "text":SYSTEM_PROMPT
                }
            ]
        }

    )



    # ==========================
    # Few-shot examples
    # ==========================

    for example in FEWSHOT_EXAMPLES:


        example_images = load_fewshot_images(
            example["folder"]
        )


        example_content = []


        example_content.append(

            {
                "type":"text",

                "text":
                    example["description"]
            }

        )


        for img in example_images:

            example_content.append(

                {
                    "type":"image",

                    "image":img
                }

            )



        example_content.append(

            {
                "type":"text",

                "text":
                json.dumps(
                    example["output"],
                    indent=4
                )
            }

        )



        messages.append(

            {
                "role":"user",

                "content":
                example_content
            }

        )



    # ==========================
    # Current task
    # ==========================


    current_content = []


    current_content.append(

        {
            "type":"text",

            "text":USER_PROMPT

        }

    )



    for img in images:

        current_content.append(

            {
                "type":"image",

                "image":img

            }

        )



    messages.append(

        {
            "role":"user",

            "content":
            current_content

        }

    )



    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )



    image_inputs, video_inputs = process_vision_info(
        messages
    )



    inputs = processor(

        text=[text],

        images=image_inputs,

        videos=video_inputs,

        padding=True,

        return_tensors="pt"

    )



    inputs = inputs.to(
        model.device
    )



    with torch.no_grad():

        output_ids = model.generate(

            **inputs,

            max_new_tokens=MAX_NEW_TOKENS

        )



    generated_ids = [

        output_ids[i][
            inputs.input_ids.shape[1]:
        ]

        for i in range(
            len(output_ids)
        )

    ]



    output_text = processor.batch_decode(

        generated_ids,

        skip_special_tokens=True,

        clean_up_tokenization_spaces=False

    )[0]


    return output_text




# =====================================================
# Parse Model JSON Output
# =====================================================


def parse_model_output(output_text):


    """
    Convert model generated text into JSON object.
    """


    try:


        cleaned = output_text.strip()



        # remove markdown json wrapper

        if cleaned.startswith("```"):


            cleaned = re.sub(
                r"```json",
                "",
                cleaned,
                flags=re.IGNORECASE
            )


            cleaned = cleaned.replace(
                "```",
                ""
            ).strip()



        result = json.loads(
            cleaned
        )


        return result, True



    except Exception as e:


        return {

            "parse_error":
                str(e),

            "raw_output":
                output_text

        }, False




# =====================================================
# Validate JSON Structure
# =====================================================


def validate_result(data):


    """
    Validate dynamic risk JSON schema.
    """


    required_root = [

        "event_detected",

        "events"

    ]


    for key in required_root:


        if key not in data:

            return False



    if not isinstance(
        data["events"],
        list
    ):

        return False



    if data["event_detected"]:


        required_event_fields = [

            "event_type",

            "location",

            "risk_level",

            "evidence",

            "recommendation"

        ]


        for event in data["events"]:


            for field in required_event_fields:


                if field not in event:

                    return False



    return True




# =====================================================
# Save Result
# =====================================================


def save_result(
        name,
        data
):


    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )


    path = os.path.join(

        OUTPUT_DIR,

        name + ".json"

    )



    with open(

        path,

        "w",

        encoding="utf-8"

    ) as f:


        json.dump(

            data,

            f,

            indent=4,

            ensure_ascii=False

        )




# =====================================================
# Main
# =====================================================


def main():


    model, processor = load_model()



    videos = sorted(

        [

            d

            for d in os.listdir(FRAME_DIR)


            if os.path.isdir(

                os.path.join(
                    FRAME_DIR,
                    d
                )

            )

        ]

    )



    print(
        f"Found {len(videos)} events."
    )



    for video_name in videos:


        print("\n======================")

        print(
            "Processing:",
            video_name
        )



        folder = os.path.join(

            FRAME_DIR,

            video_name

        )



        images, filenames = load_video_frames(
            folder
        )



        if len(images) == 0:


            print(
                "No frames found."
            )

            continue




        start_time = time.time()



        try:


            # ==========================
            # Model inference
            # ==========================

            raw_output = inference(

                model,

                processor,

                images

            )


            inference_success = True



            # ==========================
            # JSON parsing
            # ==========================

            analysis_result, parse_success = parse_model_output(
                raw_output
            )



            # ==========================
            # Schema validation
            # ==========================

            schema_valid = False


            if parse_success:


                schema_valid = validate_result(
                    analysis_result
                )



        except Exception as e:


            raw_output = str(e)


            analysis_result = {

                "runtime_error":
                    str(e)

            }


            inference_success = False

            parse_success = False

            schema_valid = False




        elapsed = time.time() - start_time



        print(
            f"Time: {elapsed:.2f}s"
        )


        print(
            "Raw Output:"
        )


        print(
            raw_output
        )



        result = {


            "video_name":
                video_name,


            "input_frames":
                filenames,


            "num_frames":
                len(images),


            "inference_success":
                inference_success,


            "json_parse_success":
                parse_success,


            "schema_valid":
                schema_valid,


            "inference_time_seconds":
                elapsed,


            "analysis_result":
                analysis_result

        }



        save_result(

            video_name,

            result

        )



        print(
            "Saved:",
            video_name+".json"
        )




if __name__ == "__main__":

    main()