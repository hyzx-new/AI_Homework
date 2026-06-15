# 智能综合助手

本项目为《人工智能基础与应用》期末考查综合项目，整合五个功能：

1. 图像识别：上传图片或选择真实样例图片，识别汽车、人脸、花草植物、小动物等类别，并保存带框标注图和 JSON 结果。
2. 文本处理：对中文短文本做正向、负向、中间三分类，并给出关键词和处理建议。
3. 语音交互：支持网页录音、离线中文语音转文字、语音指令意图识别，并判断语句类型，包括疑问、肯定、否定、指令、感叹、其他。
4. 智能推荐：根据用户画像、兴趣文本和交互标注数据生成个性化推荐。
5. 联网搜索：输入关键词后调用在线搜索页面，展示标题、链接和摘要，并保存搜索记录。

## 项目结构

- `web_app.py`：Flask 网页后端。
- `templates/index.html`：综合功能网页。
- `src/`：图像识别、文本处理、语音交互、推荐算法模块。
- `src/web_search.py`：联网搜索模块，无需额外 API Key。
- `scripts/prepare_data.py`：生成四类数据标注 JSON。
- `scripts/generate_report.py`：生成课程报告。
- `data/images/`：真实样例图片，包含汽车、人脸、花草植物、小动物。
- `annotations/`：标注数据和网页运行结果 JSON。
- `outputs/`：上传文件、识别结果、标注图片和样例运行结果。
- `models/`：图像识别模型和 Vosk 中文离线语音模型。
- `report/`：课程报告。

## 运行方法

推荐双击 `run_web.bat`，浏览器打开：

```text
http://127.0.0.1:5004
```

也可以在命令行运行：

```powershell
cd /d D:\桌面\序号_姓名_学号_智能综合助手
.venv\Scripts\python.exe web_app.py --host 127.0.0.1 --port 5004
```

首次运行如未安装依赖，双击 `run_project.bat` 会创建 `.venv` 并安装依赖，然后生成标注、样例结果、报告和压缩包。

## 标注文件

- `annotations/image_annotations.json`
- `annotations/text_annotations.json`
- `annotations/voice_annotations.json`
- `annotations/recommendation_annotations.json`
- `annotations/dataset_annotations.json`

网页操作后还会把结果保存到：

- `outputs/image_results/`
- `outputs/web_results/`
- `outputs/audio_uploads/`
- `annotations/web_interaction_results.json`

## 注意

请使用项目自带 `.venv` 运行，不建议直接使用全局 Anaconda 环境，避免 NumPy、OpenCV、Matplotlib 版本冲突。
