# LeafSense AI

**Intelligent Plant Health Detection** · Built by [P Siddhartha](https://github.com/siddhartha1240)

LeafSense AI analyzes a leaf photograph with a trained ResNet50 model. It ranks 15 crop and condition pairs across tomato, potato and bell pepper. An interactive Grad-CAM overlay lets you inspect which parts of the image influenced the result.

[Run locally](#run-locally) · [Evaluation](#evaluation) · [Field limitations](#field-limitations) · [Technical audit](audit/TECHNICAL_REPORT.md) · [Deploy](#deploy-to-streamlit-community-cloud)

![LeafSense AI homepage with its leaf scanner and PlantVillage evaluation summary](docs/home.png)

## Explore the app

| Page | What you can do |
| --- | --- |
| Scan | Upload a JPEG or PNG, or use a camera. Review the preview, ranked matches, full score distribution and inference time. Compare the original, heatmap and adjustable overlay. |
| Library | Search all 15 classes by crop or health status. Find typical symptoms, possible causes and general care guidance. |
| Analytics | Compare model metrics, accuracy and loss curves, confusion matrices and dataset splits from the executed notebook. |
| History | Revisit results in the current session, download standalone HTML reports, print to PDF or clear history. |
| About | Review the dataset, model architecture, deployment and project limitations. |

**Auto Detect** is the default. It selects the largest of the 15 original model outputs. The optional crop controls limit the ranking to tomato (10 classes), potato (3) or bell pepper (2), including each healthy class. They preserve the original scores and flag a disagreement with the overall winner. The explanation, guidance, history and report follow the selected result.

## Run locally

Use 64-bit Python 3.13 and Git. The trained model is included in the repository. The app runs on CPU without API keys, a separate dataset download or training.

~~~sh
git clone https://github.com/siddhartha1240/LeafSense-AI.git
cd LeafSense-AI
~~~

**Windows PowerShell**

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

**Linux**

~~~bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
~~~

Open [localhost:8501](http://localhost:8501). The first scan loads TensorFlow and the model. Camera capture requires browser permission and localhost or HTTPS.

Use one well-lit, fully visible leaf. The app accepts still JPEG and PNG files up to 10 MiB, with at least 32 pixels on each side and up to 16 megapixels. The server processes uploads in memory. The app keeps scan history in the current Streamlit session and does not save uploaded photos to disk. Downloaded reports remain on your device.

## Evaluation

The [executed notebook](plant_disease_detection.ipynb) compared three models on the [PlantVillage subset published by emmarex](https://www.kaggle.com/datasets/emmarex/plantdisease). Removing 14 exact RGB duplicates left **20,624** images from 20,638 files. Stratified splits with seed 42 assigned 12,374 images to training, 4,125 to validation and 4,125 to testing.

ResNet50 had the highest validation accuracy and was selected for deployment. Precision, recall and F1 are macro averages on the test split. Each correct prediction requires both the crop and the condition to match.

| Model | Validation accuracy | Test accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **ResNet50** | **93.89%** | **93.07%** | **93.97%** | **92.55%** | **92.96%** |
| EfficientNetB0 | 93.36% | 92.51% | 92.75% | 92.21% | 92.20% |
| Baseline CNN | 74.16% | 74.38% | 76.85% | 68.35% | 68.57% |

A replay with the shipped model matched all 225 entries of the notebook's ResNet50 confusion matrix, with **3,839 of 4,125** exact predictions. The split was reconstructed from the source data because the original file manifests were unavailable.

[Per-image replay](audit/heldout_scores.csv) · [Notebook confusion matrix](audit/notebook_confusion.csv) · [Class indices and recall](audit/TECHNICAL_REPORT.md#class-index-and-test-recall)

## Field limitations

**The 93.07% result applies to the PlantVillage test split.** Real photographs can differ in lighting, background, scale and visible leaf shape. Tomato accounts for 15,997 of the 20,624 images. Potato accounts for 2,152, including only 31 healthy potato test images.

In a small challenge using 34 externally sourced photographs, Auto Detect identified the crop in 23 cases. Of 17 images with both crop and condition labels, 7 matched exactly. On 11 potato images it recognized potato 5 times and got the full label right 3 times. It called 6 potatoes tomato. These deliberately selected cases expose failure modes. Their source captions and annotations do not establish population-wide accuracy.

- The classifier always selects a known pair, even for unsupported crops or unrelated images. A potato with late blight can receive a high tomato late blight score.
- Scores are uncalibrated. The 70% warning is a display heuristic. High scores can be wrong.
- Grad-CAM highlights regions associated with a score, including background features. It cannot establish the cause of a symptom.
- Confirm crop identity and consult a local agricultural specialist before treatment decisions.

See the [technical report](audit/TECHNICAL_REPORT.md) and [source-linked field results](audit/field_scores.csv) for individual scores, label quality, pipeline checks and a proposed field validation strategy. The [earlier decoder audit](INFERENCE_AUDIT.md) documents the JPEG preprocessing correction.

## How inference works

1. `engine.py` validates the file with Pillow. TensorFlow decodes the original bytes into three RGB channels, resizes bilinearly to 224 × 224 and divides by 255 once. EXIF orientation is applied to the display copies.
2. `deployment_model.keras` restores the 0–255 scale, reverses channels to BGR and subtracts channel means inside the model. Applying additional ResNet preprocessing would change the input.
3. `crops.py` ranks the 15 softmax outputs using the exact order in [class_names.json](class_names.json). Grad-CAM uses the selected score and `cam_features`. The app omits the map if it cannot produce a valid explanation.
4. `app.py` handles navigation, caching and session state. `art.py`, `style.css` and `.streamlit/config.toml` define the interface. `guide.py` supplies the care notes and report template.

**Keep the executed notebook in the repository.** `evidence.py` reads its saved outputs as JSON for metrics, charts and the PlantVillage example montage. Running the app never executes training cells. General disease references include [UC IPM](https://ipm.ucanr.edu/agriculture/tomato/) and [University of Minnesota Extension](https://extension.umn.edu/agriculture/specialty-crops/vegetable-farming/disease-management/early-blight-in-tomato-and-potato).

## Test the application

Run the following with the virtual environment active. On Windows you can also use `.\.venv\Scripts\python.exe` in place of `python`.

~~~sh
python -m pip check
python -m unittest test_local -v
~~~

The tests use the included notebook montage and saved model to exercise JPEG and PNG inference, invalid inputs, all four crop settings, class ordering, Grad-CAM and reports. The optional [offline audit script](audit_inference.py) supports a full replay with separately obtained data. [Reproduction instructions](audit/TECHNICAL_REPORT.md#7-limits-and-reproduction) cover its additional inputs. Raw datasets and private photographs are excluded from Git.

## Deploy to Streamlit Community Cloud

1. Sign in to [Community Cloud](https://share.streamlit.io/) with access to the GitHub repository. Select **Create app**, then choose an existing app.
2. Enter `siddhartha1240/LeafSense-AI`, branch `main` and entry point `app.py`.
3. In **Advanced settings**, select **Python 3.13**. No secrets are required.
4. Select **Deploy**. Review the build logs, then verify a scan, the overlay and a downloaded report. TensorFlow startup and memory use depend on the host.

[requirements.txt](requirements.txt) defines the runtime dependencies. The Starlette pin preserves compatibility with Streamlit's media handling. See Streamlit's [dependency guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) and [deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

---

**Project** · Automated Plant Disease Detection Using Deep Learning and Cloud Deployment.

**Developer** · P Siddhartha
