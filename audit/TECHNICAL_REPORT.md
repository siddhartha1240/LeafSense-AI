# Why potato photos are being labeled tomato or bell pepper

**The strongest evidence points to poor generalization to field photographs.** The current browser app, the deployed model and an independent implementation of the notebook's preprocessing all produced the same winners and scores on the three reported files. I reproduced wrong-crop predictions on independent images with source labels. The model can be very confident when wrong.

The previous audit corrected a JPEG decoder difference. This audit found no additional inference defect that explains the behavior. Auto Detect still compares the original 15 outputs. No retraining, crop override, score adjustment or interface change was made.

## 1. Reproduction in the browser

I uploaded the three local potato files in Edge using Auto Detect, checked the displayed scores and Grad-CAM targets, downloaded the reports and confirmed all three entries in History. I used the crop suggested by the filenames as a hypothesis. Their biological labels have no independent confirmation, so these three files are excluded from all accuracy figures.

| Local image | Predicted joint class | Top score | Strongest potato class | Potato score |
|---|---|---:|---|---:|
| Potato 1, JPEG | Tomato late blight | 64.5619% | Late blight | 0.1936% |
| Potato 2, JPEG | Tomato late blight | 87.4517% | Late blight | 12.4900% |
| Potato 3, JPEG | Bell pepper bacterial spot | 77.6861% | Early blight | 4.6512% |

Each score is a raw softmax output for a single crop-and-condition pair. The crop name comes from the winning pair. There is no separate species verification step. Forcing a potato label would hide the top result. The existing 70% warning would flag only the first image.

## 2. Software, model and export checks

| Check | Evidence and outcome |
|---|---|
| Upload path | `app.py` passes the original bytes to `engine.decode`. Only a separate display copy is thumbnailed. The browser reused the same session across all three files and showed the new result each time. |
| Image decoding | Cell 16 and the app use TensorFlow decoding with three RGB channels and animations disabled. EXIF orientation affects only the preview and overlay. None of the three local files had an orientation tag. |
| Size and normalization | TensorFlow's default bilinear resize to 224 × 224, float32, division by 255 once. The old Pillow JPEG decoder changed the scores on all three files but gave the same three winners. Its replacement was already present at the start of this audit. |
| Embedded transforms | Cell 19 and the graph multiply by 255, reverse channels and subtract BGR means 103.939, 116.779, 123.68 with unit variances. A probe confirmed the numerical input to ResNet50. No extra application-side ResNet preprocessing is needed. |
| Evaluation mode | Inference uses `training=False`. Random augmentation and dropout are inactive. The app extracts features for Grad-CAM without changing the output. |
| Class indices | All 15 JSON entries equal the executed class list in cell 4 and the sorted order in cell 16. Cell 27 takes argmax in this order. Auto Detect uses the same argmax, including tie order. See the full index table below. |
| Artifact integrity | The project model and separately downloaded deployment copy have identical SHA-256 digests. The Keras archive passed its CRC check. All weights are finite. The model loads without compilation and has 23,618,447 parameters, an RGB input and a 15-way softmax. |
| Prediction parity | On all 34 external inputs and the three local potato files, the full app inference path and a direct call using the notebook pipeline agreed on all scores. Maximum absolute difference was 0.0. The reference used the same saved weights. |
| Output checks | In the batched replay, every app input tensor was checked against cell 16. Every output had 15 finite values in [0, 1] summing to one within 0.000001. Auto Detect matched argmax on each row. |

The exact deployment SHA-256 was `5a22fe63c088f13d968575509a61843267e6a0954248ba0588f60863793b9beb`. The original training checkpoint was unavailable. A matching deployment copy checks file integrity, while the replay below checks behavior against the executed notebook.

## 3. Reconstructed held-out evaluation

The [PlantVillage subset used in the notebook](https://www.kaggle.com/datasets/emmarex/plantdisease) yielded 20,638 files in the expected directory. Repeating cell 6's RGB pixel deduplication removed 14 exact duplicates with zero conflicting groups. Sorted paths and two stratified splits with seed 42 in scikit-learn 1.7.2 reproduced 12,374 training, 4,125 validation and 4,125 test items. The original CSV manifests were inaccessible, so exact membership cannot be independently certified.

The new replay used the saved deployment model with batches of 32 and all 4,125 reconstructed test images. To inspect the reported issue first, I put potato images first without changing the membership. **All 225 cells of the 15 × 15 confusion matrix match the notebook.** This strongly supports a faithful export. Aggregate agreement cannot prove bitwise weight or per-image equality.

| True crop | Tested | Crop correct | Exact class correct |
|---|---:|---:|---:|
| Tomato | 3,200 | 3,187 (99.59%) | 2,932 (91.62%) |
| Potato | 431 | 426 (98.84%) | 422 (97.91%) |
| Bell Pepper | 494 | 488 (98.79%) | 485 (98.18%) |
| All | 4,125 | 4,101 (99.42%) | 3,839 (93.07%) |

[Per-image test scores](heldout_scores.csv) include expected class, winner, winning score, expected-class score and runner-up. [The reference matrix](notebook_confusion.csv) was transcribed from the executed ResNet50 plot in cell 27. Its accuracy, macro precision, macro recall and macro F1 reproduce the notebook's displayed 0.930667, 0.939740, 0.925546 and 0.929612.

For potato, 426 of 431 crops and 422 of 431 exact labels were correct. Five potatoes went to tomato and none went to bell pepper. Of 200 potato late blight images, 197 were correct, one was called tomato late blight (82.18%), one tomato early blight (55.59%) and one healthy potato (67.96%). Even within the original domain, crop confusion is possible.

## 4. Independent field challenge

These are 34 deliberately chosen external photographs, including difficult views. Their reference labels come from source captions or dataset annotations. They are not laboratory diagnoses or a representative random sample of farms. Percentages from such small groups should not be used as deployment accuracy estimates.

| Source crop | Crop correct | Exact crop and condition correct |
|---|---:|---:|
| Potato | 5 / 11 | 3 / 11 |
| Tomato | 4 / 4 | 3 / 4 |
| Bell pepper | 14 / 19 | 1 / 2 |
| Total | 23 / 34 | 7 / 17 |

Seventeen [PlantDoc test images](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset/blob/master/test_labels.csv) were checked for bell pepper identity only. The dataset's generic leaf or leaf-spot labels cannot establish healthy status or a bacterial cause. The other two pepper photographs had explicit bacterial spot captions, one from an extension handbook and one from a seed company. Source authority varies.

Of the 11 potato images, six were called tomato. Four of six potato late blight images were called tomato late blight, including three with scores above 90%. The remaining two were called potato early blight and potato late blight. The bell pepper failure on local image 3 was reproduced in the app. No source-labeled potato in the independent set produced that specific confusion.

[All field predictions](field_scores.csv) include raw scores, runner-up, per-image pipeline comparison, caption, source links and file digests. There were no exact RGB duplicates against the original dataset. A secondary check found no grayscale thumbnail correlation above 0.90 among these and the local potato photos, or against the original data. Transformed or related images may still exist.

### Source-labeled disease examples

| Source | Expected | Predicted | Top score | Expected score |
|---|---|---|---:|---:|
| [NDSU early Fig. 1a](https://www.ndsu.edu/agriculture/extension/publications/early-blight-potato) | Potato · Early blight | Potato · Early blight | 93.4795% | 93.4795% |
| [NDSU early Fig. 1b](https://www.ndsu.edu/agriculture/extension/publications/early-blight-potato) | Potato · Early blight | Tomato · Late blight | 65.3782% | 0.2531% |
| [NDSU early Fig. 3a](https://www.ndsu.edu/agriculture/extension/publications/early-blight-potato) | Potato · Early blight | Potato · Early blight | 99.9962% | 99.9962% |
| [NDSU early Fig. 5](https://www.ndsu.edu/agriculture/extension/publications/early-blight-potato) | Potato · Early blight | Tomato · Healthy | 85.2782% | 3.3649% |
| [NDSU late Fig. 1](https://www.ndsu.edu/agriculture/extension/publications/late-blight-potato) | Potato · Late blight | Tomato · Late blight | 69.5714% | 0.0022% |
| [NDSU late Fig. 2](https://www.ndsu.edu/agriculture/extension/publications/late-blight-potato) | Potato · Late blight | Potato · Early blight | 49.0499% | 9.17e-06% |
| [NDSU late Fig. 3](https://www.ndsu.edu/agriculture/extension/publications/late-blight-potato) | Potato · Late blight | Tomato · Late blight | 98.5815% | 0.0054% |
| [NDSU late Fig. 5](https://www.ndsu.edu/agriculture/extension/publications/late-blight-potato) | Potato · Late blight | Tomato · Late blight | 94.9088% | 5.0618% |
| [NDSU late Fig. 7](https://www.ndsu.edu/agriculture/extension/publications/late-blight-potato) | Potato · Late blight | Potato · Late blight | 43.8023% | 43.8023% |
| [Sandia Seed](https://www.sandiaseed.com/blogs/news/spots-on-pepper-leaves) | Bell Pepper · Bacterial spot | Bell Pepper · Healthy | 68.3882% | 31.5145% |
| [UC IPM](https://ipm.ucanr.edu/home-and-landscape/early-blight-on-potatoes/) | Potato · Early blight | Potato · Late blight | 99.8742% | 0.0916% |
| [UMD potato-late](https://extension.umd.edu/resource/late-blight-tomato-and-potato) | Potato · Late blight | Tomato · Late blight | 99.9995% | 0.0002% |
| [UMD tomato-early](https://extension.umd.edu/resource/early-blight-tomatoes) | Tomato · Early blight | Tomato · Early blight | 72.5040% | 72.5040% |
| [UMD tomato-halo](https://extension.umd.edu/resource/early-blight-tomatoes) | Tomato · Early blight | Tomato · Early blight | 93.4266% | 93.4266% |
| [UMD tomato-late](https://extension.umd.edu/resource/late-blight-tomato-and-potato) | Tomato · Late blight | Tomato · Late blight | 99.9258% | 99.9258% |
| [UMD tomato-severe](https://extension.umd.edu/resource/early-blight-tomatoes) | Tomato · Early blight | Tomato · Late blight | 89.6826% | 9.4475% |
| [PNW handbook](https://pnwhandbooks.org/node/3228/print) | Bell Pepper · Bacterial spot | Bell Pepper · Bacterial spot | 49.3499% | 49.3499% |

## 5. What likely drives the gap

**Framing and backgrounds differ sharply.** All 431 held-out potato images were square. All 11 external potato images were rectangular, with median long-to-short side ratio 1.33. Direct resizing matches training, but it can distort a rectangular leaf. The local photographs show surrounding plants and cropped foliage.

As a rough background measure, I resized each RGB image to 100 × 100 for analysis only. In the five-pixel outer border I counted pixels whose green channel exceeded both red and blue by more than ten levels. The median was 0.26% on held-out potatoes and 61.89% on external potatoes. The three local values were 45.37%, 73.05% and 70.68%. This measures a shift in the inputs. It cannot prove which features the model used or whether background removal would help.

**The class distribution is uneven.** Of 20,624 unique photos, tomato accounts for 15,997 (77.56%), potato 2,152 (10.43%) and bell pepper 2,475 (12.00%). Training included 1,140 tomato late blight images, 600 potato late blight images and just 91 healthy potato images. Imbalance is a possible contributor. The relative effects of imbalance, similar symptoms, lighting, framing and background have not been separated experimentally.

**Confidence does not establish crop identity.** The classifier has to choose one of 15 known pairs. A high score can occur on a visually unfamiliar photo. Four incorrect joint predictions on the 17 disease-labeled examples exceeded 90%. Simply increasing the warning threshold cannot solve this.

## 6. Recommended next experiment

1. **Lock an external benchmark before training.** Have crop specialists verify both species and condition. Collect whole leaves and close-ups from multiple farms, devices, seasons and cultivars, including healthy potato, both blights on both hosts, pepper bacterial spot, lookalikes and unsupported inputs. Reserve new locations and plants for final testing. Keep these audit examples as diagnostic cases.
2. **Separate competing explanations.** Compare matched photos of the same leaf against plain and natural backgrounds, with and without surrounding foliage. On validation data compare the current resize with aspect-preserving alternatives. Keep the deployed pipeline unchanged until an improvement replicates.
3. **Compare transfer-learning candidates separately.** Preserve the current model as a baseline. Compare additional field data alone, class-balanced training and a shared backbone with an auxiliary crop head. Fine-tune upper layers at a lower learning rate after head training. Avoid forcing a crop or renormalizing the disease scores.
4. **Require field evidence before promotion.** Report per-crop recall, exact-label macro F1, potato-to-tomato and potato-to-pepper errors, calibration and coverage at each abstention threshold. Evaluate any uncertainty or unsupported-image detector on independent negatives. Report uncertainty intervals by farm or plant. Retain a rollback copy.

## 7. Limits and reproduction

I could not compare original checkpoint tensors, verify the original manifest line by line, authenticate the three personal photos, independently diagnose the public images or validate live farm accuracy. No cloud execution, training, model replacement or probability adjustment was performed. All tests here are local.

Run from the project directory. Use fresh paths for the split and replay outputs. The first command requires scikit-learn 1.7.2 and Pillow. The rest use the application environment. The optional field command requires the original bytes named by case ID with a .jpg suffix, including the PNG example, and verifies each file digest. Only labels, links and measurements are retained in the audit.

~~~powershell
python audit_inference.py split .venv/plantvillage-audit.zip .venv/audit-split.json
.\.venv\Scripts\python.exe audit_inference.py replay .venv/plantvillage-audit.zip .venv/audit-split.json --output .venv/replay.csv
.\.venv\Scripts\python.exe audit_inference.py field .venv/field-audit
.\.venv\Scripts\python.exe -m unittest test_local -v
~~~

### Class index and test recall

| Index | Exact JSON label | Test support | Correct | Recall |
|---:|---|---:|---:|---:|
| 0 | `Pepper__bell___Bacterial_spot` | 199 | 196 | 98.49% |
| 1 | `Pepper__bell___healthy` | 295 | 289 | 97.97% |
| 2 | `Potato___Early_blight` | 200 | 199 | 99.50% |
| 3 | `Potato___Late_blight` | 200 | 197 | 98.50% |
| 4 | `Potato___healthy` | 31 | 26 | 83.87% |
| 5 | `Tomato_Bacterial_spot` | 426 | 381 | 89.44% |
| 6 | `Tomato_Early_blight` | 200 | 156 | 78.00% |
| 7 | `Tomato_Late_blight` | 381 | 348 | 91.34% |
| 8 | `Tomato_Leaf_Mold` | 190 | 186 | 97.89% |
| 9 | `Tomato_Septoria_leaf_spot` | 354 | 336 | 94.92% |
| 10 | `Tomato_Spider_mites_Two_spotted_spider_mite` | 335 | 298 | 88.96% |
| 11 | `Tomato__Target_Spot` | 281 | 208 | 74.02% |
| 12 | `Tomato__Tomato_YellowLeaf__Curl_Virus` | 642 | 630 | 98.13% |
| 13 | `Tomato__Tomato_mosaic_virus` | 74 | 72 | 97.30% |
| 14 | `Tomato_healthy` | 317 | 317 | 100.00% |
