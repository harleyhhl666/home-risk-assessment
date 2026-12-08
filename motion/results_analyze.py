import os
import json
from collections import Counter
import statistics


# =====================================================
# Configuration
# =====================================================

RESULT_DIR = "qwen_results"

OUTPUT_FILE = "qwen_statistics.json"



# =====================================================
# Load Results
# =====================================================


def load_results():

    results=[]

    files=sorted(
        [
            f
            for f in os.listdir(RESULT_DIR)
            if f.endswith(".json")
        ]
    )


    for f in files:

        path=os.path.join(
            RESULT_DIR,
            f
        )

        try:

            with open(
                path,
                "r",
                encoding="utf-8"
            ) as fp:

                data=json.load(fp)

                results.append(data)

        except Exception as e:

            print(
                "Failed:",
                f,
                e
            )


    return results



# =====================================================
# Statistics
# =====================================================


def analyze(results):


    total=len(results)


    inference_success=0
    parse_success=0
    schema_success=0


    event_detected_count=0


    inference_times=[]


    event_types=Counter()

    risk_levels=Counter()

    locations=Counter()


    total_events=0

    max_events=0



    subtle_categories=Counter()



    for item in results:


        # -------------------------
        # Basic
        # -------------------------

        if item.get(
            "inference_success",
            False
        ):
            inference_success+=1


        if item.get(
            "json_parse_success",
            False
        ):
            parse_success+=1


        if item.get(
            "schema_valid",
            False
        ):
            schema_success+=1



        # -------------------------
        # Time
        # -------------------------

        if (
            "inference_time_seconds"
            in item
        ):

            inference_times.append(
                item[
                    "inference_time_seconds"
                ]
            )



        # -------------------------
        # Events
        # -------------------------

        analysis=item.get(
            "analysis_result",
            {}
        )


        if analysis.get(
            "event_detected",
            False
        ):

            event_detected_count+=1



        events=analysis.get(
            "events",
            []
        )


        total_events+=len(events)

        max_events=max(
            max_events,
            len(events)
        )



        for event in events:


            event_type=event.get(
                "event_type",
                "unknown"
            )

            event_types[event_type]+=1



            risk=event.get(
                "risk_level",
                "unknown"
            )

            risk_levels[risk]+=1



            loc=event.get(
                "location",
                "unknown"
            )

            locations[loc]+=1



            # subtle risk

            if event_type in [

                "clothes_falling",

                "pet_movement",

                "lighting_change",

                "furniture_change"

            ]:

                subtle_categories[
                    event_type
                ]+=1




    # =================================================
    # Generate Report
    # =================================================


    report={


        "basic_statistics":
        {

            "total_videos":
                total,


            "inference_success":
                inference_success,


            "inference_success_rate":
                round(
                    inference_success/total,
                    4
                ),


            "json_parse_success":
                parse_success,


            "json_parse_success_rate":
                round(
                    parse_success/total,
                    4
                ),


            "schema_valid":
                schema_success,


            "schema_valid_rate":
                round(
                    schema_success/total,
                    4
                )

        },



        "inference_time":
        {

            "average_seconds":
                round(
                    statistics.mean(
                        inference_times
                    ),
                    3
                )
                if inference_times
                else 0,


            "min_seconds":
                round(
                    min(inference_times),
                    3
                )
                if inference_times
                else 0,


            "max_seconds":
                round(
                    max(inference_times),
                    3
                )
                if inference_times
                else 0,


            "p50_seconds":
                round(
                    statistics.median(
                        inference_times
                    ),
                    3
                )
                if inference_times
                else 0

        },



        "event_detection":
        {

            "detected_videos":
                event_detected_count,


            "detection_rate":
                round(
                    event_detected_count/total,
                    4
                )

        },



        "event_statistics":
        {

            "total_events":
                total_events,


            "average_events_per_video":
                round(
                    total_events/total,
                    3
                ),


            "max_events_in_one_video":
                max_events

        },



        "event_type_distribution":
            dict(event_types),



        "risk_level_distribution":
            dict(risk_levels),



        "location_distribution":
            dict(locations),



        "subtle_risk_distribution":
            dict(subtle_categories)

    }


    return report




# =====================================================
# Main
# =====================================================


def main():


    results=load_results()


    print(
        f"Loaded {len(results)} results."
    )


    report=analyze(
        results
    )


    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            report,
            f,
            indent=4,
            ensure_ascii=False
        )


    print(
        "Statistics saved:",
        OUTPUT_FILE
    )



    print(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        )
    )



if __name__=="__main__":

    main()