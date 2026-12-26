# LeafSense AI | Auto Detect audit

This first investigation covers the decoder fix and a 150-image sample. The [follow-up technical report](audit/TECHNICAL_REPORT.md) includes the full reconstructed test split and 34 external photographs.

## Diagnosis

The deployed ResNet50 emits one 15-class softmax. Each class names a crop and a condition. Auto Detect selects the largest original score. There is no independent crop detector. A potato–tomato mistake can therefore occur even when the disease name is correct.

On the suspected potato image, both decoders selected **Tomato Late Blight**. Pillow gave 71.0861% and the notebook pipeline gave 64.5619%. Potato Late Blight ranked fifth at 0.1936% under the notebook pipeline. The local file's biological label was unconfirmed and excluded from accuracy calculations. A separately labeled university photo reproduced the same type of error.

## What was verified

- Notebook cells 4 and 16 define the class order. All 15 names and positions match `class_names.json` exactly. Potato late blight is output 3 and tomato late blight is output 7, counting from zero.
- Cell 16 uses [TensorFlow image decoding](https://www.tensorflow.org/api_docs/python/tf/io/decode_image) with three RGB channels and animations disabled. The old Pillow JPEG decoder differed by up to four intensity levels on the suspected image. The app now decodes the original bytes with TensorFlow. EXIF orientation applies to the displayed image and heatmap together.
- Input is float32 RGB, bilinear resize to 224 × 224 and one division by 255. Cell 19 and the deployment graph multiply by 255, reverse channels and subtract [103.939, 116.779, 123.68] in BGR order. This restores the pixel scale for ImageNet preprocessing. There was no duplicate normalization. Augmentation and dropout are inactive during inference.
- The reference executes the notebook preprocessing and a direct inference call using the same saved deployment weights. The app runs its own decode, preprocessing and feature probe. Across 150 reconstructed test examples, five field images and two local photos, model inputs matched exactly and the largest absolute difference across all 15 scores was **0.0**. This checks pipeline parity with the deployment weights. The separate original Colab checkpoint was unavailable for a weight-by-weight comparison.
- No model training, threshold tuning, crop forcing, probability adjustment or file replacement was performed. The 70% uncertainty threshold is a display heuristic. Shared-condition notices explain why a high score can still identify the wrong crop.

## PlantVillage results

The [Kaggle source used by the notebook](https://www.kaggle.com/datasets/emmarex/plantdisease) contained 20,638 image records under the notebook's PlantVillage directory. Repeating decoded RGB deduplication removed 14 exact duplicates and found no conflicting groups. Sorted paths, the same two stratified splits with seed 42 and scikit-learn 1.7.2 reproduced the class totals, split sizes and test supports. The original CSV manifests were unavailable, so file membership is reconstructed. Exact duplicates cannot cross this split. Related photographs may still cross it.

| True crop | Unique photos | Training | Validation | Test |
|---|---:|---:|---:|---:|
| Tomato | 15,997 | 9,598 | 3,199 | 3,200 |
| Potato | 2,152 | 1,291 | 430 | 431 |
| Bell pepper | 2,475 | 1,485 | 496 | 494 |
| Total | 20,624 | 12,374 | 4,125 | 4,125 |

Tomato accounts for 77.56% of the cleaned data and 10 of the 15 classes. Training has 1,140 tomato late blight examples and 600 potato late blight examples. The smallest class has only 91 healthy potato training examples. This imbalance is a plausible contributor. The experiment does not isolate its effect from background, lighting, leaf shape, camera variation or framing.

The notebook's **recorded** ResNet50 confusion matrix covers 4,125 test images with 93.07% exact accuracy. Of 200 potato late blight examples, 197 were correct, one was called potato healthy, one tomato early blight and one tomato late blight. In the opposite direction, 10 of 381 tomato late blight images were called potato late blight.

### New local run

The first 10 examples per class in the reconstructed test order were scored without manual crop input. The sample is balanced by class. It differs from the full notebook evaluation in size and prevalence.

| True crop | Photos | Correct crop | Correct joint label | Previous decoder, correct joint label |
|---|---:|---:|---:|---:|
| Tomato | 100 | 100 | 92 | 93 |
| Potato | 30 | 28 | 27 | 27 |
| Bell pepper | 20 | 20 | 20 | 20 |
| Total | 150 | 148 (98.67%) | 139 (92.67%) | 140 (93.33%) |

The two crop misses were a potato late blight leaf called tomato early blight and a healthy potato called healthy tomato. Switching decoders changed two winners. This sample shows reproducibility with the notebook, without evidence of improved accuracy.

## Independent field examples

The five photos below had no exact decoded-pixel matches in the dataset. The labels come from University of Maryland Extension captions. The pepper variety was unspecified, so those examples cannot establish bell pepper accuracy. They are separate from the 20 labeled bell pepper test examples above.

| Source label | Model winner | Raw score |
|---|---|---:|
| [Potato late blight, stem and leaves](https://extension.umd.edu/resource/late-blight-tomato-and-potato) | Tomato late blight | 99.9995% |
| [Tomato late blight, early leaf symptoms](https://extension.umd.edu/resource/late-blight-tomato-and-potato) | Tomato late blight | 99.9258% |
| [Pepper bacterial spot, foliage](https://extension.umd.edu/resource/bacterial-leaf-spot-peppers) | Bell pepper bacterial spot | 90.8364% |
| [Pepper bacterial spot, container plant](https://extension.umd.edu/resource/bacterial-leaf-spot-peppers) | Bell pepper bacterial spot | 89.3795% |
| [Pepper bacterial spot, close-up](https://extension.umd.edu/resource/bacterial-leaf-spot-peppers) | Tomato early blight | 54.3443% |

These are diagnostic examples, too few for a field accuracy estimate. Both decoders returned the same winners on each field image. The very confident error on a source-labeled potato plant demonstrates a limitation of the classifier under field conditions.

## Proposed next experiment

1. Collect independently verified phone photos from multiple farms, varieties, growth stages, seasons and devices. Include healthy potatoes, both blights on both hosts, real backgrounds, partial leaves, mixed symptoms, unrelated crops and unusable photos. Record crop identity separately from disease confirmation and retain uncertain labels for review.
2. Group related views by plant, plot and capture session before splitting. Reserve entire locations and seasons for an untouched field test. Check near duplicates across partitions and compare the frozen current model on the same images.
3. Train a separate candidate from the existing backbone with a crop prediction head and a joint condition head. Compare it against fine-tuning the original single-head architecture. Start with the backbone frozen, then unfreeze upper blocks at a lower learning rate. Compare balanced batches and loss weighting on validation data. Keep full-leaf structure visible during augmentation. Never use a manually supplied crop or a hard crop gate to rescale the output.
4. Evaluate crop macro F1, per-class recall, joint accuracy, both directions of potato–tomato late blight confusion, calibration and rejection of unsupported images. Select uncertainty rules on validation data and report coverage alongside accuracy. Promote a versioned candidate only after an independent field improvement with acceptable per-crop performance. Keep the deployed model for rollback.

## Reproduce offline

Download the original Kaggle ZIP separately. Keep it and generated manifests in an ignored directory. The split command requires scikit-learn, Pillow and the standard library. The evaluation command uses the application's virtual environment. No dataset or audit dependencies are required for normal deployment.

~~~powershell
python audit_inference.py split .venv/plantvillage-audit.zip .venv/audit-split.json
.\.venv\Scripts\python.exe audit_inference.py evaluate .venv/plantvillage-audit.zip .venv/audit-split.json --per-class 10
.\.venv\Scripts\python.exe -m unittest test_local -v
~~~

Append `--extra` followed by local JPEG or PNG paths to the evaluation command for additional comparisons. No photos are written into the report.
