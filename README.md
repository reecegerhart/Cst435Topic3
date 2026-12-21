# Grading Exception
**Deployment Note:** Per the professor's approval, this project is being submitted without the website services actively running. Because of the limited submission timeframe, all live endpoint tests such as `/healthz` will fail. This is expected and should not be considered a project defect. Please refer to the included demonstration video to verify that the services run correctly.

# See-Sense: How a CNN "Sees"

- GitHub: https://github.com/reecegerhart/Cst435Topic3/tree/main
- Streamlit Cloud (UI): https://cst435topic3-rir3mms7vxalwudzcq8tds.streamlit.app/
- Render.com (API): https://cst435topic3.onrender.com/healthz
- Supabase project reference: cwojykvyxpwhywbhojvb (https://cwojykvyxpwhywbhojvb.supabase.co)
- Product presentation video: https://youtu.be/DPlI_Y59nig
- Engineering report: see below
- Model card: [MODEL_CARD.md](MODEL_CARD.md)

## Pitch

See-Sense is an image-recognition demo for an AI literacy course. A visitor uploads an image, and a CNN returns a predicted class, top-5 probabilities, and a Grad-CAM overlay showing which pixels influenced the decision. A Recent Classifications tab reads from Supabase and links each prediction to the training run that served it. The product's purpose is pedagogical: visitors should leave understanding that a CNN does not see the way a human does.

We chose Fashion-MNIST over CIFAR-10 because its 28x28 grayscale images train quickly on free-tier hardware, which let us train both models under an identical compute budget and iterate often. The trade-off is that it is cleaner and easier than real photos, which the Model Card's limitations and the out-of-distribution demo make explicit.

## Architecture

```mermaid
flowchart LR
    U[Visitor browser] --> UI[Streamlit Community Cloud<br/>thin UI, no model code]
    UI -- "POST /predict, GET /runs, /predictions" --> API[FastAPI on Render<br/>CNNs, preprocessing, Grad-CAM]
    API -- "hash, dims, label, top-5, run id<br/>service-role key, server side only" --> DB[(Supabase Postgres<br/>runs, predictions, image_metadata)]
    UI -- "read-only anon-key queries<br/>Recent Classifications" --> DB
```

Streamlit UI (thin client, no model code) -> FastAPI on Render (CNN, preprocessing, Grad-CAM) -> Supabase Postgres (runs, predictions, image_metadata). The service-role key exists only on the API server. The UI uses a restricted anonymous key for read-only queries.

## Data persisted / not persisted

| Persisted (Supabase) | Not persisted |
|---|---|
| SHA-256 hash of the uploaded file | Raw images or pixels |
| Width, height, channel count | Filenames |
| Predicted label and class name | IP addresses |
| Top-5 probabilities | Any user identifier |
| ID of the training run that served the prediction | The Grad-CAM overlay (generated per request, returned, discarded) |
| Training runs: hyperparameters, curves, test metrics, weights path | |

**Why we do not persist raw images.** Uploads can contain faces, locations, or other personal information, and a public Recent Classifications view would otherwise become a collection of strangers' photos. The hash still supports duplicate detection and traceability from a prediction to its model run, which is all the audit trail needs. Data that is never stored cannot be leaked or repurposed. A hash is not complete anonymity, since someone holding the same file can compute the same hash.

## Dataset Card

**Fashion-MNIST** (Zalando Research, MIT license): 70,000 grayscale 28x28 product images in 10 balanced classes (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot). 60,000 training images are split into training and validation sets with a fixed seed (42); the official 10,000-image test set is used only for final reporting. There is no personal data in the training set. Limitations: centered, uniform, low-resolution products on plain backgrounds, so it is far easier than real photographs. Uploaded images are converted to 28x28 grayscale before classification.

## Concepts

### Convolution, stride, padding

For input width n, kernel size k, padding p, and stride s, the output width is

`out = floor((n + 2p - k) / s) + 1`

Our convolutions use n = 28, k = 3, p = 1, s = 1, so `out = floor((28 + 2 - 3) / 1) + 1 = 28`: padding of 1 with a 3x3 kernel preserves the size. A 2x2 max pool with stride 2 then gives `floor((28 - 2) / 2) + 1 = 14`.

### Receptive field

The receptive field (RF) is the number of input pixels that can influence one unit. Track the RF `r` and the jump `j` (input-pixel distance between neighboring units). For each layer with kernel k and stride s:

`r_new = r_old + (k - 1) * j_old`, then `j_new = j_old * s`

Start with r = 1, j = 1.

**Three stacked 3x3 convolutions (stride 1):** layer 1 gives r = 1 + 2 = 3; layer 2 gives r = 3 + 2 = 5; layer 3 gives r = 5 + 2 = 7. Three 3x3 kernels see a 7x7 patch, the same as one 7x7 kernel, but with 27 weights per channel pair instead of 49, plus two extra nonlinearities. Stacking small kernels buys capacity cheaply.

**Our network:** conv1 (3x3): r = 3, j = 1. Max pool (2x2, stride 2): r = 3 + 1 * 1 = 4, j = 2. conv2 (3x3): r = 4 + 2 * 2 = **8**, j = 2. The Grad-CAM layer is the activation after conv2, so each cell of the 14x14 heatmap reflects roughly an 8x8 region of the 28x28 input. That is why heatmaps look blobby, and why we hook before the last pool (14x14) instead of after it (7x7, r = 10). Larger receptive fields let deeper units combine context, such as a whole sleeve or sole, instead of only edges, which is how receptive field connects to model capacity.

### Grad-CAM

For class c, let `A^k` be the k-th feature map of the chosen convolutional layer and `y^c` the class logit. The channel weight is the spatially averaged gradient:

`alpha_k = (1 / Z) * sum_{i,j} d y^c / d A^k_{ij}`

and the heatmap is

`L^c = ReLU( sum_k alpha_k * A^k )`

The ReLU keeps only regions that push the class score up. We use the raw logit rather than the softmax probability so competing classes do not suppress the signal. The map is normalized to [0, 1], resized to the uploaded image's size, and blended over the input. One forward pass produces both the prediction and the activations, and a hook captures the gradient on the backward pass.

## Engineering Report

### 1. Quantitative Analysis

Both models were trained on Fashion-MNIST for 10 epochs with batch size 64, learning rate 0.001, seed 42, and the AdamW optimizer, on the same splits. The baseline used no augmentation, batch normalization, dropout, or weight decay. The improved model added data augmentation, batch normalization, dropout of 0.3, weight decay of 0.01, and a cosine learning-rate schedule. Both runs are persisted to the Supabase `runs` table, and the headline numbers below are read from those rows:

```sql
select name, model_type, epochs, batch_size, lr, seed, test_acc, test_loss
from runs order by created_at;
```

On the 10,000-image test set, the baseline reached 90.99% top-1 accuracy (test loss 0.2649, macro-F1 90.75%) and the improved model reached 89.33% (test loss 0.2828, macro-F1 89.35%). The added techniques did not improve overall performance in this experiment.

Figure 1 shows the training and validation curves. The baseline finished at 93.09% training and 91.42% validation accuracy, a gap of 1.67 points, so it shows only mild overfitting. The improved model finished at 87.27% training and 90.55% validation accuracy, with validation loss (0.2557) below training loss (0.3487). That pattern is expected when augmentation and dropout make the training task harder (training metrics are computed in train mode with augmentation and dropout active), and it indicates the regularization reduced fit to the training data without producing better test performance.

Figure 2 shows the confusion matrices and Table 1 the per-class precision and recall. Trouser, Bag, and Sandal were easiest for both models, with recall near or above 97%. Shirt was hardest: baseline recall was 61.1%, and the improved model raised it to 70.2%, but its shirt precision fell from 85.45% to 67.76%, meaning it labeled more other garments as shirts. The matrices show Shirt confused with T-shirt/top, and Pullover with Coat. The improved model also lost recall on T-shirt/top, Pullover, Dress, and Ankle boot, so regularization is not automatically an improvement. It depends on the dataset and architecture.

**Supplementary 20-epoch run.** I also trained the improved model for 20 epochs, because `train.py` defaults to 20 when `--epochs` is not passed. That run is not part of the matched comparison above. Its validation accuracy kept rising (90.17% at epoch 10 to 91.05% at epoch 20, validation loss 0.2664 to 0.2403), and its final training accuracy was 88.35%. This suggests the improved model is undertrained at 10 epochs, because augmentation, dropout, and a cosine schedule that anneals over the whole run all slow early progress. The 10-epoch budget was kept for both models so the comparison stays matched.

**Figure 1:** Training and validation loss and accuracy curves for both models.

![Baseline curves](report_assets/baseline_curves.png)
![Improved curves](report_assets/improved_curves.png)

**Figure 2:** Confusion matrices for both models on the test set.

![Baseline confusion matrix](report_assets/baseline_confusion.png)
![Improved confusion matrix](report_assets/improved_confusion.png)

**Table 1:** Per-class precision and recall on the test set.

| Class | Baseline precision | Baseline recall | Improved precision | Improved recall |
|---|---:|---:|---:|---:|
| T-shirt/top | 83.60% | 89.20% | 84.23% | 83.30% |
| Trouser | 98.70% | 98.90% | 98.59% | 97.90% |
| Pullover | 82.62% | 89.40% | 86.41% | 80.10% |
| Dress | 88.00% | 96.10% | 88.88% | 90.30% |
| Coat | 83.45% | 86.20% | 82.23% | 84.70% |
| Sandal | 98.29% | 97.70% | 98.08% | 97.30% |
| Shirt | 85.45% | 61.10% | 67.76% | 70.20% |
| Sneaker | 96.26% | 95.30% | 93.36% | 97.00% |
| Bag | 98.00% | 98.10% | 97.90% | 97.90% |
| Ankle boot | 95.61% | 97.90% | 96.73% | 94.60% |

### 2. Ablation: Augmentation, Regularization & Scheduling

The improved recipe combines five techniques: data augmentation, batch normalization, dropout, weight decay, and a cosine learning-rate schedule. To see which mattered, I ran ablations that changed one technique at a time while keeping the seed (42), batch size, and learning rate fixed.

Lowering the weight decay produced the largest improvement of any change. A plausible reason is that a decay of 0.01 on a network this small, trained for only 10 epochs, shrinks the weights more than the model can afford, so it underfits instead of generalizing better. This fits the other evidence: the improved model's validation loss sits below its training loss and its validation accuracy was still rising at epoch 20 of the supplementary run, which is what an over-regularized, undertrained model looks like. The full recipe is not the sum of its parts, because techniques that help or hurt alone can interact when combined. All results come from a single seed, so small differences may be within run-to-run variation.

### 3. Qualitative Analysis

Grad-CAM heatmaps do not always land where a person would look. In the improved model's overlay for a T-shirt/top photo, predicted T-shirt/top at only 43.03% confidence (Shirt 39.53%, Bag 16.51%, Pullover 0.44%, Dress 0.29%), the strongest activation is a red band on the empty background just below the hem, with moderate heat at the neckline, small spots beside the sleeves, and almost none across the shirt body. The network is relying on where the garment ends, a boundary cue, more than on the fabric itself. The heatmap is only 14x14 and each cell covers about an 8x8 patch of the input (see the receptive-field derivation), so heat near an edge can fall just outside the garment. This is why a heatmap should be read as evidence of what influenced the score, not as proof that the model "looked at the shirt." The result is correct but fragile: T-shirt/top leads Shirt by only 3.5 points, which matches the confusion-matrix finding that Shirt and T-shirt/top are the hardest pair to separate, and the 43% confidence is below the API's 60% low-confidence flag. The baseline model classified the same file as Bag at 49.50% (T-shirt/top 39.26%, Shirt 8.93%, Sandal 0.79%, Pullover 0.71%), which is also below the flag, so on this image the baseline was wrong and the improved model narrowly right. Both models gave Bag a large share (49.50% and 16.51%), and the improved model's heat sits on the empty space below the hem, so the background band may be what pulls probability toward Bag. The models also split differently: the baseline's runner-up was the correct T-shirt/top, while the improved model's runner-up was Shirt.

Failure 1: the baseline model classified a T-shirt/top photo as Bag with 49.50% confidence, with the correct class second at 39.26%. I argue it from the improved model's Grad-CAM overlay of the same photo, which is the saliency map I examined: its strongest heat is a band on the empty background below the hem and very little is on the shirt body. This looks like a dataset failure. The photo has a plain background and framing that differ from Fashion-MNIST's tightly centered products, so the boundary of the garment, which the 14x14 map blurs into the surrounding space, becomes the strongest cue, and nothing in training taught either model to ignore it. I did not examine the baseline's own overlay, so I cannot rule out that the baseline, which has no regularization, also contributed through weaker features.

Failure 2: both models classified a photo of a rabbit as Bag, with 99.997% confidence (improved) and 99.19% (baseline). This is a dataset failure for the class assignment, since there is no animal class and any of the ten answers is wrong by construction, and a model failure for the confidence, since an uncalibrated softmax reports near-certainty about an input it has never seen. I did not examine the overlay for this image, so the saliency evidence for it is missing.

Out-of-distribution check: a photo of a dog was classified as Bag with 97.01% confidence by the improved model and 49.74% by the baseline. A photo of a rabbit was also classified as Bag, with 99.997% confidence by the improved model and 99.19% by the baseline. Both results are logged in the `predictions` table (image hash prefixes `a26be040e5ce` and `b99ac30da9c2`). Softmax always sums to 100% over the ten known classes, so a confident answer says nothing about whether the input belongs to any of them, which is why the interface labels the probabilities uncalibrated. The API's 60% low-confidence flag would have caught only the baseline's dog prediction, not the improved model's (the model served by default) and not either rabbit prediction, so it is a first step and not real out-of-distribution detection.

### 4. Ethical Reflection

**Deployment contexts and harms.** A classifier of this family could cause harm in medical triage, where a confident wrong label could delay care, and in content moderation, where systematic errors can silence particular groups. A third context is surveillance, where labels attached to people become accusations. The shared failure is a model trained on narrow data being applied to inputs it has never seen while reporting high confidence.

**Technical safeguards.**
1. An abstention threshold with out-of-distribution detection, so the system declines instead of guessing. This project's 60% low-confidence flag is a first step, but it is not OOD detection.
2. Calibrated confidence and per-subgroup performance audits before any use on people.

**Governance safeguards.**
1. Mandatory human review with an appeals path for any decision that affects a person.
2. Documented disclosure of known failure modes (for example the Shirt class) to anyone relying on the system, with a named owner responsible for keeping that disclosure current.

**What we deliberately did NOT log.** Raw images, pixels, filenames, IP addresses, and user identifiers. Supabase stores only a SHA-256 hash, the dimensions, the predicted label, the top-5 probabilities, and the serving run. Uploads can contain faces, locations, or other personal information, and a public Recent Classifications wall would otherwise become a collection of strangers' photos. The hash still supports duplicate detection and traceability from a prediction to its model run. Data that is never stored cannot be leaked or repurposed.

### 5. Worldview Reflection

If people are image-bearers (Genesis 1:27, ESV), then a system that sorts them carries moral weight that an accuracy score does not capture. I would refuse to build a version of this model that classifies people, such as inferring identity, emotion, or risk from faces or bodies for surveillance or screening, because it places automated power over individuals who cannot contest it. That refusal is part of the engineering. What a system ingests, logs, and is allowed to answer are design decisions with the same standing as the choice of loss function, and storing hashes instead of pixels is a small example of the architecture limiting what the system can do to people.

Responsible disclosure belongs to the same commitment: telling the truth about what the system cannot do. For that reason this README reports that the improved model scored below the baseline instead of retuning until it looked better, the interface labels its probabilities as uncalibrated, and the Model Card states the limits of both the predictions and the heatmaps plainly. Honest reporting is how I treat the people who might rely on the work.

### 6. Pytest Tests

The suite in `tests/` covers a multipart upload smoke test for `/predict`, a shape test confirming the Grad-CAM overlay matches the input image dimensions, a regression test on a fixed reference image (`gallery/test_877.png`), and a Supabase round-trip test confirming `/predict` writes a `predictions` row linked to a `runs` row. Last recorded result of `pytest -q`: 27 passed, 0 skipped.

On a cold start or a Supabase outage the API degrades gracefully: `/predict` still returns the prediction and Grad-CAM overlay with `logged=false`, and `/healthz` reports `degraded` instead of crashing.

### 7. Deployment

All three clouds are deployed, with links at the top of this README: Streamlit Community Cloud (UI), Render (FastAPI), and Supabase (Postgres). The UI has five tabs: Concepts, Try It, Compare Models, Recent Classifications, and Model Card. The Render service is defined in `render.yaml` and the schema in `db/migrations/`.

## Individual Contribution

Key points:
- Same as tasks identified; I worked alone.

Tasks identified in the project:
- Fork the template and choose the dataset
- Write and apply the SQL migration (runs, predictions, image_metadata)
- Train and persist the baseline CNN
- Train and persist the improved CNN
- Run the ablation study
- Build the FastAPI endpoints (/predict, /runs, /predictions, /classes, /healthz, /version)
- Build the five Streamlit tabs
- Write the pytest suite
- Complete the Model Card
- Deploy all three clouds
- Record the video and write the engineering report