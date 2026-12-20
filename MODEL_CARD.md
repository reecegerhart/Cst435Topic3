# Model Card: See-Sense

## Model Details

See-Sense serves two small convolutional neural networks (CNNs) built with PyTorch that classify 28x28 grayscale images into the ten Fashion-MNIST clothing classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot.

**Baseline CNN.** Two convolutional blocks (3x3 kernels, 16 then 32 filters, padding 1, ReLU, 2x2 max pooling) followed by a fully connected head (1568 -> 64 -> 10). No regularization.

**Improved CNN.** The same layer widths plus batch normalization after each convolution and dropout (p = 0.3) in the classifier. It is trained with three further techniques: data augmentation (random horizontal flip and a random shift of up to 2 px), weight decay of 0.01, and a cosine learning-rate schedule.

**Training setup (identical for both models).** 10 epochs, batch size 64, base learning rate 0.001, AdamW optimizer, cross-entropy loss, seed 42, and the same train/validation/test splits. Every run is saved to the Supabase `runs` table, and the numbers in this card come from those saved runs.

**Explanations.** Each prediction comes with a Grad-CAM heatmap. It is computed from the gradient of the predicted class's logit with respect to the last convolutional block's activations (a 14x14 map), averaged per channel, used to weight the activations, summed, and passed through a ReLU. Each heatmap cell reflects roughly an 8x8 patch of the input (see the receptive-field derivation in the README). The heatmap shows where the model looked. It does not prove the prediction is correct.

**Model owner:** Reece Gerhart (individual project, AIT-204 Topic 3).

## Intended Use

See-Sense is an educational demonstration of how an image classifier can be trained, evaluated, deployed across three clouds, and explained. It is meant to help visitors understand that a CNN does not see the way a person does.

**Out of scope.** The models must not be used for medical triage, content moderation, surveillance, or any decision about a person. They are trained on one small, clean, centered dataset and have no way of recognizing inputs they were not trained on.

## Data

**Dataset.** Fashion-MNIST (Zalando Research, MIT license): 70,000 grayscale 28x28 product images in 10 balanced classes, 60,000 for training and 10,000 for testing. The 60,000 training images are split into training and validation sets with a fixed seed. All headline metrics are reported on the official 10,000-image test set, which is never used for training or model selection.

**Why this dataset.** Small grayscale images train in minutes on free-tier or CPU hardware, so both models could be trained under an identical budget and re-run often.

**Uploads.** Images uploaded to the app are converted to 28x28 grayscale before classification. Photos that look nothing like Fashion-MNIST products (backgrounds, color, people, animals) are out of distribution.

**Personal data.** The training data contains no personal information. Uploaded images are not stored (see Privacy).

## Model Performance

All numbers are on the 10,000-image test set, from the saved runs.

| Model | Test accuracy | Test loss | Macro-F1 | Final train acc | Final val acc |
|---|---:|---:|---:|---:|---:|
| Baseline | 90.99% | 0.2649 | 90.75% | 93.09% | 91.42% |
| Improved | 89.33% | 0.2828 | 89.35% | 87.27% | 90.55% |

The improved model did not beat the baseline. Training accuracy for the improved model is lower than its validation accuracy because augmentation and dropout are active during training, so the training numbers are not directly comparable to validation numbers. The combined recipe was kept as trained and reported honestly instead of being retuned to look better.

**Per-class behavior.** Trouser, Bag, and Sandal are easiest for both models (recall near or above 97%). Shirt is hardest: baseline recall is 61.1% and the improved model reaches 70.2%, but improved Shirt precision falls from 85.45% to 67.76%. Shirt is commonly confused with T-shirt/top, and Pullover with Coat. The full per-class table is in the README.

**Ablation (contribution of each technique).** Lowering the weight decay gave the largest improvement of any single change. An additional 20-epoch run of the improved model was still improving at epoch 20, which suggests it is undertrained at the 10-epoch budget used for the matched comparison.

## Privacy and Data Storage

**Stored per prediction (Supabase `predictions` and `image_metadata`):** the SHA-256 hash of the uploaded file, its width, height, and channel count, the predicted label and class name, the top-5 probabilities, and the ID of the training run that served the prediction.

**Not stored:** raw images or pixels, filenames, IP addresses, and any user identifier. The Grad-CAM overlay is generated on request and returned to the browser. It is not saved.

**Why.** Uploads can contain faces, locations, or other personal information, and a public Recent Classifications view would otherwise become a collection of strangers' photos. The hash is enough for duplicate detection and for tracing a prediction back to its model run. A hash is not complete anonymity, since someone who already holds the same file can compute the same hash.

**Access.** The service-role key lives only on the API server (Render). The Streamlit UI reads recent results with a restricted anonymous key. Model weights are plain PyTorch `state_dict` files committed to the repository and loaded with `weights_only=True`, so no pickled code is executed.

## Limitations

- **Narrow, clean data.** Fashion-MNIST is centered, grayscale, low resolution, and uniform. Strong test results do not predict performance on real photographs.
- **Uncalibrated, overconfident probabilities.** Softmax always sums to 100% over the ten known classes, so a confident answer says nothing about whether the input belongs to any of them. No temperature scaling or calibration was applied. The API flags predictions below 60% confidence as low confidence, but a high score can still be wrong.
- **No out-of-distribution detection.** A photo of a dog or a person will still be assigned one of the ten clothing classes.
- **Weak classes.** Shirt, T-shirt/top, Pullover, and Coat are frequently confused. The improved model trades Shirt precision for recall.
- **Regularization did not help here.** On this small network and dataset, the added techniques lowered test accuracy, so "improved" describes the recipe, not the result.
- **Grad-CAM limits.** Heatmaps are coarse (14x14 upsampled), show correlation rather than reasoning, and can look convincing when the prediction is wrong.
- **Single seed.** Results come from one seed (42), so small differences between models may be within run-to-run variation.

## Ethical Considerations

**Deployment contexts where this kind of model could cause harm.** In medical triage, a confident wrong label could delay care. In content moderation, systematic errors can silence particular groups. In surveillance, labels attached to people become accusations. The common failure is a model trained on narrow data being applied to inputs it has never seen while reporting high confidence.

**Safeguards a responsible deployment would require.**
- Technical: (1) an abstention threshold with out-of-distribution detection, so the system declines instead of guessing (this project's 60% low-confidence warning is a first step); (2) calibrated confidence and per-subgroup performance audits before any use on people.
- Governance: (1) mandatory human review with an appeals path for any decision that affects a person; (2) documented disclosure of known failure modes (for example the Shirt class) to anyone relying on the system, with a named owner responsible for updates.

**What we deliberately did not log:** raw images, pixels, filenames, IP addresses, and user identifiers.

**Honest reporting.** The interface shows real evaluation results, labels its probabilities as uncalibrated, and states that the improved model scored below the baseline. A convincing heatmap is not evidence that a prediction is correct.

**Worldview note.** I hold that people are made in the image of God (Genesis 1:27, ESV), so I would not build a version of this model that classifies people from faces or bodies. Telling users plainly what the system cannot do is part of the same commitment.