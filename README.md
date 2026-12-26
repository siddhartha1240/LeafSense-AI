<h1 align="center">
  <img src="docs/leafsense.svg" width="100%" alt="LeafSense AI — Intelligent Plant Health Detection">
</h1>

<p align="center">
  <strong>Photograph a leaf, compare possible causes of damage and see what influenced the prediction.</strong>
</p>

<p align="center">
  <a href="https://leafsense-ai-1240.streamlit.app/"><img alt="Live Demo - Open App" src="https://img.shields.io/badge/Live%20Demo-Open%20App-087756?style=for-the-badge&amp;logo=streamlit&amp;logoColor=white&amp;labelColor=FF4B4B"></a>
  <a href="plant_disease_detection.ipynb"><img alt="Open the notebook" src="https://img.shields.io/badge/Open%20the%20notebook-103F32?style=for-the-badge&amp;logo=jupyter&amp;logoColor=C6F779"></a>
</p>

<p align="center">
  <a href="#model-performance"><img alt="PlantVillage test accuracy 93.07%" src="https://img.shields.io/badge/PlantVillage%20test-93.07%25-087756?style=for-the-badge&amp;labelColor=103F32"></a>
  <a href="#supported-plants-and-diseases"><img alt="3 supported crops" src="https://img.shields.io/badge/Crops-3-087756?style=for-the-badge&amp;labelColor=103F32"></a>
  <a href="#supported-plants-and-diseases"><img alt="15 classes" src="https://img.shields.io/badge/Classes-15-087756?style=for-the-badge&amp;labelColor=103F32"></a>
  <a href="https://leafsense-ai-1240.streamlit.app/"><img alt="Live on Streamlit Community Cloud" src="https://img.shields.io/badge/Streamlit%20Cloud-Live-087756?style=for-the-badge&amp;labelColor=103F32"></a>
</p>

<h2 align="center">Project overview</h2>

Brown spots can look similar on very different plants. LeafSense AI helps gardeners and growers compare a photograph with **15 possible matches** across **tomato, potato and bell pepper**. Each match pairs a crop with a disease, pest or healthy appearance.

Students and developers can follow a prediction from the photo to the model's scores, inspect a heatmap and check the experiments behind the app. The model can get the crop wrong in real gardens, so use the result as a starting point for a closer look.

<p align="center"><strong>Contents</strong></p>
<p align="center">
  <a href="#project-overview">Overview</a> ·
  <a href="#website-preview">Screenshots</a> ·
  <a href="#key-features">Features</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#supported-plants-and-diseases">Crops</a><br>
  <a href="#dataset-and-preprocessing">Dataset</a> ·
  <a href="#deep-learning-models">Models</a> ·
  <a href="#model-performance">Results</a> ·
  <a href="#explainable-ai">Grad-CAM</a> ·
  <a href="#technology-stack">Tech stack</a><br>
  <a href="#project-structure">Files</a> ·
  <a href="#installation-and-usage">Installation</a> ·
  <a href="#live-deployment">Deployment</a> ·
  <a href="#limitations-and-future-improvements">Limitations</a> ·
  <a href="#developer">Developer</a>
</p>

<p align="center"><img src="docs/divider.svg" alt="" width="90%"></p>

<h2 align="center">Website preview</h2>

These screenshots come from the running Streamlit app. The result and heatmap show **one Auto Detect scan** of a bell pepper leaf from the notebook. Its score describes that single prediction. Select any image to enlarge it.

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>Homepage</strong><br><br>
      <a href="docs/home.png"><img width="100%" src="docs/home.png" alt="LeafSense home page with the animated leaf scanner and PlantVillage results"></a>
    </td>
    <td width="50%" align="center" valign="top">
      <strong>Scan workspace</strong><br><br>
      <a href="docs/scan.png"><img width="100%" src="docs/scan.png" alt="Scan page with Auto Detect selected and upload and camera controls"></a>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>Prediction results</strong><br><br>
      <a href="docs/prediction.png"><img width="100%" src="docs/prediction.png" alt="The top match is bell pepper bacterial spot, with a confidence gauge and two alternatives"></a>
    </td>
    <td width="50%" align="center" valign="top">
      <strong>Grad-CAM</strong><br><br>
      <a href="docs/grad-cam.png"><img width="100%" src="docs/grad-cam.png" alt="Original bell pepper leaf, heatmap and adjustable overlay from the same scan"></a>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <strong>Disease library</strong><br><br>
      <a href="docs/library.png"><img width="100%" src="docs/library.png" alt="Library filters and example cards for bell pepper and potato leaves"></a>
    </td>
    <td width="50%" align="center" valign="top">
      <strong>Analytics dashboard</strong><br><br>
      <a href="docs/analytics.png"><img width="100%" src="docs/analytics.png" alt="Bar chart and table comparing the three trained models"></a>
    </td>
  </tr>
</table>

<h2 align="center">Key features</h2>

| What you want to do | How LeafSense helps |
| --- | --- |
| Check a leaf | Upload a JPEG or PNG, or use the camera. Preview the photo before running the scan. |
| Identify an unknown crop | **Auto Detect** compares all 15 classes. If you already know the crop, filter the ranking to it. The original scores stay intact and a warning flags a different overall winner. |
| Compare possible matches | See the top matches, a confidence gauge, processing time and all 15 scores. A warning flags scores below 70%. |
| Inspect the evidence | Compare the photo with the Grad-CAM heatmap and adjust the overlay's opacity. |
| Decide what to check next | Search the library by crop, condition or health status. Read about common symptoms, possible causes, prevention and general care. |
| Explore the experiments | Compare three models, training curves, class errors and image counts in the analytics dashboard. |
| Keep a record | Revisit or clear session history. Download an HTML report that opens offline and can be printed to PDF. |

<h2 align="center">How it works</h2>

```mermaid
flowchart LR
    A("Upload<br/>leaf photo") --> B("Prepare<br/>image")
    B --> C("ResNet50<br/>model")
    C --> D("Predict crop<br/>and condition")
    D --> E("Show<br/>confidence")
    E --> F("Grad-CAM<br/>heatmap")
    F --> G("Suggest<br/>next steps")
    classDef input fill:#DCFCE7,stroke:#168057,color:#103F32,stroke-width:2px
    classDef model fill:#103F32,stroke:#30A579,color:#FFFFFF,stroke-width:2px
    classDef result fill:#CCF5EF,stroke:#0F8976,color:#083E36,stroke-width:2px
    classDef guide fill:#E7F9BC,stroke:#75A824,color:#203B11,stroke-width:2px
    class A,B input
    class C model
    class D,E result
    class F,G guide
    linkStyle default stroke:#41A77B,stroke-width:2px
```

The model gives each crop and condition pair a score. In Auto Detect, the highest score determines the result. The app then explains that result and retrieves the matching care notes from its library.

<h2 align="center">Supported plants and diseases</h2>

| Plant | Diseases and pests | Healthy class | Total |
| --- | --- | --- | ---: |
| **Tomato** | Bacterial spot, early blight, late blight, leaf mold, Septoria leaf spot, two-spotted spider mite, target spot, yellow leaf curl virus, mosaic virus | Healthy tomato | 10 |
| **Potato** | Early blight, late blight | Healthy potato | 3 |
| **Bell pepper** | Bacterial spot | Healthy bell pepper | 2 |

A *class* is one possible answer. Potato late blight and tomato late blight count separately. The [class file](class_names.json) preserves the exact order of the model's 15 answers.

<p align="center"><img src="docs/divider.svg" alt="" width="90%"></p>

<h2 align="center">Dataset and preprocessing</h2>

The [training notebook](plant_disease_detection.ipynb) uses the [PlantVillage subset shared by emmarex on Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease). It removed **14 exact duplicates** from **20,638 images**, leaving **20,624 unique images**. The split kept roughly the same class proportions in each group.

| Group | Images | Share | Purpose |
| --- | ---: | ---: | --- |
| Training | 12,374 | ≈ 60% | Learn patterns from examples |
| Validation | 4,125 | ≈ 20% | Compare models and select the best one |
| Test | 4,125 | ≈ 20% | Measure performance on reserved images |

- **Resize and scale.** TensorFlow reads three color channels (RGB), resizes each photo to 224 × 224 pixels and divides the pixel values by 255 once.
- **Vary training examples.** Random flips, rotations, zoom and brightness changes let the model see variations of a leaf during training. Scans skip these changes.
- **Prepare for ResNet50.** The saved model restores the pixel scale, reverses RGB to BGR and subtracts the average channel values used in pretraining. The app does this automatically.

<h2 align="center">Deep learning models</h2>

| Model | How it learns |
| --- | --- |
| **Baseline CNN** | A convolutional neural network learns small patterns such as edges and spots, then combines them into larger shapes. This model started from scratch. |
| **EfficientNetB0** | A compact network reuses features it learned from a large image collection called ImageNet. |
| **ResNet50** | Connections between earlier and later layers help a deep network keep useful information as it learns more complex patterns. |

Both pretrained models used **transfer learning**. The notebook first taught a new output layer to recognize leaf classes, then adjusted some of the later layers to fit the plant images.

<h2 align="center">Model performance</h2>

**ResNet50 was selected because it had the highest validation accuracy, 93.89%.** A correct answer requires both the crop and condition to match. The test set was reserved for evaluation.

| Model | Validation accuracy | Test accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **ResNet50** | **93.89%** | **93.07%** | **93.97%** | **92.55%** | **92.96%** |
| EfficientNetB0 | 93.36% | 92.51% | 92.75% | 92.21% | 92.20% |
| Baseline CNN | 74.16% | 74.38% | 76.85% | 68.35% | 68.57% |

**Precision** measures how often a predicted class was right. **Recall** measures how many actual examples of that class the model found. **F1** balances the two. The notebook averages each metric across the 15 classes, giving every class equal weight.

<details>
<summary><strong>How the saved model was checked</strong></summary>

The original lists of test filenames were unavailable, so the audit reconstructed the split using the same data cleaning and random seed. The included model got **3,839 of 4,125** predictions right and reproduced every count in the notebook's confusion matrix, which records each actual class against each predicted class.

[Per-image scores](audit/heldout_scores.csv) · [Confusion matrix](audit/notebook_confusion.csv) · [Class-by-class results](audit/TECHNICAL_REPORT.md#class-index-and-test-recall)

</details>

<h2 align="center">Explainable AI</h2>

**Grad-CAM** creates a heatmap of the image regions that contributed most to a prediction. In the [bell pepper example](docs/grad-cam.png), compare the warm area on the lower left of the heatmap with the spots on the original leaf.

Move the opacity slider to check whether the highlighted areas line up with visible damage. The map is approximate and can highlight the background. It cannot pinpoint individual lesions. If the model produces no usable map, the app says so.

<p align="center"><img src="docs/divider.svg" alt="" width="90%"></p>

<h2 align="center">Technology stack</h2>

<h3 align="center">Machine learning and imaging</h3>
<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&amp;logo=python&amp;logoColor=white">
  <img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&amp;logo=tensorflow&amp;logoColor=white">
  <img alt="Keras" src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&amp;logo=keras&amp;logoColor=white">
  <img alt="ResNet50" src="https://img.shields.io/badge/ResNet50-0B6648?style=for-the-badge">
  <img alt="Pillow" src="docs/pillow.svg">
</p>

Python runs the app. TensorFlow and Keras load ResNet50, score the image and compute Grad-CAM. Pillow validates photos and prepares the preview and overlay.

<h3 align="center">Data analysis and evaluation</h3>
<p align="center">
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&amp;logo=numpy&amp;logoColor=white">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&amp;logo=pandas&amp;logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&amp;logo=scikitlearn&amp;logoColor=151515">
  <img alt="Matplotlib" src="docs/matplotlib.svg">
  <img alt="Kaggle" src="https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&amp;logo=kaggle&amp;logoColor=092446">
</p>

Kaggle hosts the dataset. NumPy and pandas organize the data, scikit-learn creates the splits and calculates metrics, and Matplotlib draws the notebook figures.

<h3 align="center">Interface and reports</h3>
<p align="center">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&amp;logo=streamlit&amp;logoColor=white">
  <img alt="Plotly" src="https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&amp;logo=plotly&amp;logoColor=white">
  <img alt="HTML5" src="https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&amp;logo=html5&amp;logoColor=white">
  <img alt="CSS3" src="https://img.shields.io/badge/CSS3-663399?style=for-the-badge&amp;logo=css&amp;logoColor=white">
  <img alt="JavaScript" src="https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&amp;logo=javascript&amp;logoColor=151515">
</p>

Streamlit handles uploads, navigation and session history. Plotly provides interactive charts. HTML and CSS style the pages and reports. A small JavaScript action opens the print dialog in the [audit report](audit/report.html).

<h3 align="center">Development tools</h3>
<p align="center">
  <img alt="Jupyter Notebook" src="https://img.shields.io/badge/Jupyter%20Notebook-F37626?style=for-the-badge&amp;logo=jupyter&amp;logoColor=white">
  <img alt="Google Colab" src="https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&amp;logo=googlecolab&amp;logoColor=191919">
  <img alt="Git" src="https://img.shields.io/badge/Git-F05032?style=for-the-badge&amp;logo=git&amp;logoColor=white">
  <img alt="GitHub" src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&amp;logo=github&amp;logoColor=white">
</p>

The Jupyter notebook records the experiments run in Google Colab. Git tracks revisions and GitHub hosts the code, model and evaluation evidence.

<h2 align="center">Project structure</h2>

```text
LeafSense-AI/
├── app.py                         Streamlit entry point and pages
├── engine.py                      Image processing, prediction and Grad-CAM
├── crops.py                       Class mapping, rankings and warnings
├── guide.py                       Care notes and downloadable reports
├── evidence.py                    Reads saved notebook outputs
├── art.py                         Botanical graphics and logo
├── style.css                      Website layout and colors
├── .streamlit/config.toml         Theme and upload settings
├── deployment_model.keras         Trained ResNet50 model
├── class_names.json               Ordered prediction labels
├── plant_disease_detection.ipynb  Executed training and evaluation notebook
├── requirements.txt               App dependencies
├── test_local.py                  Automated tests
├── audit_inference.py             Offline evaluation tools
├── audit/                         Technical report and prediction tables
└── docs/                          README artwork and screenshots
```

Keep the executed notebook in place. The app reads its saved charts, measurements and sample photos without running the training cells.

<p align="center"><img src="docs/divider.svg" alt="" width="90%"></p>

<h2 align="center">Installation and usage</h2>

You need **Git** and **64-bit Python 3.13**. The trained model is included. You can run it on a CPU without downloading the dataset, training a model or signing up for an API key.

**1. Download the repository**

```sh
git clone https://github.com/siddhartha1240/LeafSense-AI.git
cd LeafSense-AI
```

**2. Create an isolated Python environment, install the packages and start the app**

Choose the commands for your computer.

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**Linux**

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

**3. Try a scan**

Open [localhost:8501](http://localhost:8501), choose **Scan Your Plant** and leave **Auto Detect** selected. Upload a clear photo of one whole leaf, then choose **Analyse leaf**. The first scan takes longer while the model loads.

- Use a still JPEG or PNG up to 10 MiB, at least 32 pixels per side and at most 16 megapixels.
- Camera capture needs browser permission and either localhost or HTTPS.
- The app processes photos in memory. Download any reports you want to keep before refreshing or clearing the session.

<details>
<summary><strong>Run the automated tests</strong></summary>

Use the Python executable from the environment you just created. On Windows, run the following commands.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest test_local -v
```

On Linux, replace the executable with `.venv/bin/python`. The tests cover the notebook and class order, invalid inputs, JPEG and PNG scans, all four crop settings, heatmaps and reports. The [offline audit](audit/TECHNICAL_REPORT.md#7-limits-and-reproduction) explains how to repeat the larger evaluation.

</details>

<h2 align="center">Live deployment</h2>

**Live Demo** [https://leafsense-ai-1240.streamlit.app/](https://leafsense-ai-1240.streamlit.app/) · [Run locally](#installation-and-usage)

Choose **Scan Your Plant** to try a photo in your browser. If the app is asleep, wake it and allow time for startup. The first scan loads the model.

The live app runs `app.py` from `main` with Python 3.13. On x86-64 Linux, the app uses the CPU build of TensorFlow 2.22.0. Other platforms use the standard TensorFlow package.

To deploy your own copy on [Streamlit Community Cloud](https://share.streamlit.io/), select **Create app** and choose the GitHub repository you have access to. Set the branch to `main`, the entry point to `app.py` and Python to **3.13** in Advanced settings. Select **Deploy** and check the first scan after startup. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

<h2 align="center">Limitations and future improvements</h2>

**The 93.07% test result applies to PlantVillage.** A real garden introduces different backgrounds, lighting and camera angles. Tomato accounts for 15,997 of the 20,624 images, compared with 2,152 potato and 2,475 bell pepper images.

| Small external photo check | Correct |
| --- | ---: |
| Crop identified across all photos | 23 of 34 |
| Crop and condition matched where both labels were available | 7 of 17 |
| Potato identified in the potato subset | 5 of 11 |

Six potato photos were classified as tomato. These deliberately selected examples reveal failure modes. They are too few to estimate farm-wide performance. See the [source-linked predictions](audit/field_scores.csv) and [full technical audit](audit/TECHNICAL_REPORT.md).

The classifier always returns a known class, even for unrelated photos. Its confidence score can be high when the prediction is wrong. The 70% warning is a rule of thumb. Confirm the result with a local agricultural specialist before making treatment decisions.

**Next steps** include collecting expert-labeled field photos, testing on farms excluded from training, comparing more balanced training sets and evaluating when the app should decline to make a prediction.

<p align="center"><img src="docs/divider.svg" alt="" width="90%"></p>

<h2 align="center">Developer</h2>

<p align="center">
  <strong>P Siddhartha</strong><br>
  <a href="https://github.com/siddhartha1240">@siddhartha1240 on GitHub</a>
</p>

<p align="center">
  <em>Automated Plant Disease Detection Using Deep Learning and Cloud Deployment</em>
</p>

<p align="center"><a href="#project-overview">Back to overview ↑</a></p>
