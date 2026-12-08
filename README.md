# 萤颐智守 · 家庭环境风险评估
挑战杯“揭榜挂帅”项目的风险识别模块，使用 Qwen2.5-VL 分析家庭场景中的环境隐患与动态事件。

## 两条分析路径
| 目录 | 输入 | 入口及输出 |
| --- | --- | --- |
| scene/ | 环境照片或短视频 | qwen_vl_test_images.py 和 qwen_vl_test_videos.py 输出结构化风险描述。 |
| motion/ | 连续视频 | dataset_generator.py 预处理视频，frame_detection.py 记录变化，frame_generator.py 提取关键帧，qwen_analysis.py 分析事件，results_analyze.py 汇总结果。 |

环境定义见 scene/environment.yml。各脚本按所在目录解析相对路径。静态流程从 images/ 或 videos/ 取输入，动态流程从 raw_videos/ 开始，并将中间数据写入 processed_videos/、logs/ 和 frames/。原始家庭场景影像需自行提供。
