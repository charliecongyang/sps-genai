# Assignments 1-3: Text, Embeddings, Image Classification and Generation API

This FastAPI application extends the Module 3 class activity with a word
embedding endpoint adapted from the Module 2 spaCy practical. It also retains
the original bigram text generation endpoint. Assignment 2 adds a CIFAR-10
image classifier using the exact two-convolution architecture specified in
the Assignment 2 PDF.

## Run with Docker

Install Docker and start its engine (Docker Desktop on macOS). From the project
root, where `Dockerfile`, `pyproject.toml`, and `uv.lock` are located, run:

```bash
docker build -t sps-genai .
docker run --rm --name sps-genai-api -p 8000:80 sps-genai
```

The first build downloads the dependencies and the `en_core_web_lg` model.
The image uses Python 3.13 and installs dependencies from `uv.lock`; no separate
model installation is required. The trained CNN weights in
`models/cifar10_cnn.pt` are copied into the image. Wait for
`Application startup complete`, then
open [the interactive API documentation](http://127.0.0.1:8000/docs).

The container listens on port 80, mapped to port 8000 on the host. Stop any
development server using port 8000 before starting the container. To stop the
container from another terminal:

```bash
docker stop sps-genai-api
```

## Run locally with uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use
Python 3.13. From the project root:

```bash
uv sync --locked --python 3.13
uv run uvicorn app.main:app --reload
```

The local server uses the same URLs as the Docker deployment.

## API endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Return `{"Hello": "World"}`. |
| GET | `/embedding?word=apple` | Return the complete word embedding. |
| POST | `/generate` | Generate text using the sample corpus and bigram probabilities. |
| POST | `/classify` | Upload an image and return its predicted CIFAR-10 class. |
| GET | `/generate-image` | Generate a PNG grid of handwritten digits. |
| GET | `/docs` | Open Swagger UI to try the endpoints. |

### Image classification (Assignment 2)

In Swagger UI, expand **POST /classify**, choose **Try it out**, upload
`examples/test_ship.png`, and select **Execute**. Or use:

```bash
curl --fail --silent --show-error \
  -X POST "http://127.0.0.1:8000/classify" \
  -F "file=@examples/test_ship.png"
```

The JSON response contains `class_id` (0-9), `class_name`, and `confidence`
(the predicted class's softmax probability). The classes, in order, are:
airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.
This is a classifier for these ten categories, so it always chooses one of
them even when a submitted image belongs to a different category. Confidence
is the model's score, not a guarantee that the prediction is correct.

The included checkpoint achieves **66.07% test accuracy** after 10 epochs
(6,607 correct predictions out of 10,000 test images). The measured results
and training history are recorded in `models/training_metrics.json`.
Two fixed test examples and their actual predictions are recorded in
`examples/predictions.json`: `test_image.png` has the true label cat, and
`test_ship.png` has the true label ship. A successful HTTP response does not
guarantee a correct prediction. Retraining can change the results; the generated
metrics and predictions files record each new run.

Images are converted to RGB, resized to 64 by 64, and scaled to [0, 1] with
`ToTensor`. CIFAR-10 contains 32 by 32 images, so the training and test images
are also resized to meet the assignment's 64 by 64 input requirement.
Training and inference share `get_transform()` to keep preprocessing identical.
The API uses evaluation mode and CPU inference, and reuses the loaded model
across requests.

Empty files return HTTP 400, files above 5 MiB or 20 megapixels return 413,
and unreadable images return 422. If the weights are missing, image requests
return 503 with the training command. The Docker build requires the weights.

#### CNN architecture

The architecture follows Part 1 of the Assignment 2 PDF. Both convolution
layers use a 3 by 3 kernel, stride 1, and padding 1. Each is followed by ReLU
and 2 by 2 max pooling with stride 2. There are no BatchNorm or Dropout layers.
The table uses PyTorch's channel-first order (channels x height x width).

| Stage | Output per image |
| --- | --- |
| RGB input | 3 x 64 x 64 |
| Conv1 (16 filters), ReLU | 16 x 64 x 64 |
| MaxPool | 16 x 32 x 32 |
| Conv2 (32 filters), ReLU | 32 x 32 x 32 |
| MaxPool | 32 x 16 x 16 |
| Flatten | 8192 |
| Linear, ReLU | 100 |
| Linear | 10 logits |

The model has 825,398 trainable parameters. Training uses raw logits with
`CrossEntropyLoss`; softmax is applied only when returning inference scores.

#### Train or retrain

From the project root:

```bash
uv sync --locked --python 3.13
uv run python train_cnn.py
```

The script downloads CIFAR-10 into `data/`, trains on its 50,000 training
images for 10 epochs, and evaluates once on its 10,000 test images. It uses
batch size 32, Adam with learning rate 0.0005, and random seed 42, following
the classroom training settings with the architecture and input size from
the assignment PDF. Apple MPS or CUDA is selected when available,
otherwise training uses the CPU. Device and epoch count can be set explicitly:

```bash
uv run python train_cnn.py --epochs 10 --device cpu
```

The outputs are `models/cifar10_cnn.pt`, `models/training_metrics.json`, and
the sample images and predictions in `examples/`. The metrics file contains the measured accuracy and
training history, including the device and PyTorch version used. Results can
vary across devices. Restart the API or rebuild the Docker image after
retraining so it uses the new weights.

Commit the weights, metrics, example image, source files, and updated
`uv.lock`. The downloaded dataset and local virtual environment are excluded
from Git and the Docker build context. If dependencies are changed, run
`uv lock` and `uv sync --locked` before rebuilding Docker.

### Word embedding

```bash
curl --fail --silent --show-error "http://127.0.0.1:8000/embedding?word=apple"
```

A successful request returns HTTP 200 and a JSON object with these fields:

| Field | Value for this request |
| --- | --- |
| `word` | `"apple"` |
| `model` | `"en_core_web_lg"` |
| `dimension` | `300` |
| `embedding` | An array containing all 300 floating-point vector values. |

The model is loaded once per application process. Following the classroom
practical, the implementation calculates `nlp(word).vector` and converts the
NumPy array to a list for the JSON response. Input is trimmed and must produce
exactly one spaCy token.

Missing or blank input, input longer than 100 characters, and input producing
multiple tokens return HTTP 422. A token without a pretrained vector returns
HTTP 404. These errors include a JSON `detail` field.

### Bigram text generation

```bash
curl --fail --silent --show-error \
  -X POST "http://127.0.0.1:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{"start_word":"the","length":20}'
```

The response contains `generated_text`. Generation samples from observed
bigram frequencies, so results can vary. `length` is the maximum number of
words, including the starting word. Generation stops early if the current
word has no observed successor.

## Code organization

| File | Responsibility |
| --- | --- |
| `app/main.py` | FastAPI routes, request/response schemas, and HTTP error handling. |
| `app/embedding_model.py` | spaCy model loading, word validation, and vector extraction. |
| `app/bigram_model.py` | Tokenization, bigram probabilities, and text sampling. |
| `app/cnn_model.py` | AssignmentCNN architecture, shared preprocessing, and image inference. |
| `train_cnn.py` | CIFAR-10 loading, model training, evaluation, and weight saving. |
| `models/cifar10_cnn.pt` | Trained CNN weights and class order. |
| `models/training_metrics.json` | Actual training history and test results. |
| `examples/` | CIFAR-10 examples, predictions, and GAN sample grids. |
| `pyproject.toml` | Project metadata and declared dependencies, including the spaCy model. |
| `uv.lock` | Resolved dependencies used for installation. |
| `Dockerfile` | Build the image and launch Uvicorn. |
| `.dockerignore` | Exclude the local virtual environment and other unnecessary build files. |
| `.gitignore` | Exclude local environments, caches, and environment variable files from Git. |

The algorithms are adapted from the Module 2 word sampling and word embeddings
practicals and integrated with the Module 3 FastAPI class activity. The CNN
architecture follows the Assignment 2 PDF; training code and settings are
adapted from Module 4 Practical 3.
The Linux dependency configuration uses the
[official uv PyTorch integration guide](https://docs.astral.sh/uv/guides/integration/pytorch/)
to install CPU wheels for Docker, while macOS uses PyPI wheels.

## Commit Assignment 2

After checking the Docker endpoint in your existing Git checkout:

```bash
git add app train_cnn.py models examples pyproject.toml uv.lock Dockerfile README.md .gitignore .dockerignore
git commit -m "Match Assignment 2 CNN architecture and retrain model"
git push
```

Use the repository URL in your assignment submission so the instructor can
clone it and follow the Docker commands above. Include the separate Part 3
calculation answers as required by the assignment page.

## Assignment 3: MNIST Image Generation

This GAN follows the architecture specified in Assignment 3 and generates
28 x 28 grayscale handwritten digits.

### API

Use GET /generate-image in Swagger UI at http://127.0.0.1:8000/docs.

- num_images: number of images, from 1 to 64; default 16.
- seed: optional integer from 0 to 4294967295 for repeatable sampling.
- Successful response: HTTP 200 with Content-Type: image/png.
- Invalid parameters return HTTP 422; missing model weights return HTTP 503.

Example request:
http://127.0.0.1:8000/generate-image?num_images=16&seed=42

The model samples random digits without taking a digit label as input.
Some generated digits may have distorted strokes.

### Architecture

Generator:
100-dimensional noise -> Linear(6272) -> reshape to 128 x 7 x 7 ->
ConvTranspose2d(128, 64) -> BatchNorm2d -> ReLU ->
ConvTranspose2d(64, 1) -> Tanh.

Discriminator:
1 x 28 x 28 image -> Conv2d(1, 64) -> LeakyReLU(0.2) ->
Conv2d(64, 128) -> BatchNorm2d -> LeakyReLU(0.2) ->
Flatten -> Linear(6272, 1) -> Sigmoid.

All convolution and transposed-convolution layers use kernel size 4,
stride 2, and padding 1.

### Training

Run `uv run --locked python train_gan.py --epochs 20 --device auto`.

The included model was trained on 60,000 MNIST training images for
20 epochs using Apple MPS, batch size 128, and random seed 42.
Training uses BCELoss and separate Adam optimizers with learning rate
0.0002 and betas=(0.5, 0.999). Pixels are normalized to [-1, 1].

Final average losses were D=0.3890 and G=2.9083.
These are adversarial training losses, not classification accuracy.

Each invocation starts a new training run. Restart the API or rebuild
Docker after retraining to load the updated weights.

### Files and deployment

- app/gan_model.py: generator and discriminator definitions.
- app/gan_generator.py: load the generator and return PNG images.
- train_gan.py: training and checkpoint saving.
- models/mnist_gan_generator.pt: trained generator weights.
- models/mnist_gan_discriminator.pt: trained discriminator weights.
- models/mnist_gan_training.json: training settings and loss history.
- examples/gan/: generated samples from each epoch and the API.

The Docker instructions above also run the GAN endpoint. Both CNN and GAN
weights are included in the image, so retraining is not required.
The API uses CPU inference and evaluation mode.

![Samples after 20 epochs](examples/gan/epoch_020.png)

<!-- assignment4:start -->
## Assignment 4: Energy-Based and Diffusion Image Generation

This implementation adapts the Module 8 classroom examples to CIFAR-10
RGB images. Both models generate unconditional 32x32 images.

### Implementation and training

- EBM: convolutional energy network trained on all 50,000 CIFAR-10
  training images for 20 epochs, with batch size 128 and Adam
  learning rate 0.0001. Training uses a replay buffer and 60 Langevin
  steps per batch.
- EBM inference freezes network parameters while computing gradients
  with respect to the sampled images. The default is 256 sampling steps.
- Diffusion: residual U-Net with widths 32, 64, 96, and 128, sinusoidal
  noise-level embeddings, and an offset cosine schedule.
- Diffusion training uses 49,000 training images and 1,000 validation
  images from the CIFAR-10 training split, for 30 epochs. Batch size is
  64; AdamW learning rate is 0.0002.
- Diffusion inference uses EMA weights and the saved training-set
  channel means and standard deviations. The default is 100 reverse
  diffusion steps.
- Final diffusion noise MSE: training 0.0541; validation 0.0544.
- Training scripts, checkpoint metadata, metrics, and preview images
  are included in the repository.

### Docker deployment

Run these commands from the repository root. Docker builds the CPU
environment from `uv.lock` and includes the trained model checkpoints.
Inference does not require a GPU or retraining.

```bash
docker build -t sps-genai-a4 .
docker run -d --name sps-genai-a4 -p 127.0.0.1:8002:80 sps-genai-a4
docker logs --tail 30 sps-genai-a4
```

Wait for `Application startup complete`, then open:
http://127.0.0.1:8002/docs

### API examples

```bash
curl --fail --silent --show-error --max-time 120 \
  "http://127.0.0.1:8002/generate-image/ebm?num_images=4&steps=256&seed=42" \
  --output examples/ebm/api_seed42.png

curl --fail --silent --show-error --max-time 120 \
  "http://127.0.0.1:8002/generate-image/diffusion?num_images=4&steps=100&seed=42" \
  --output examples/diffusion/api_seed42.png
```

Both endpoints return a PNG image grid with content type `image/png`.

| Parameter | EBM | Diffusion |
| --- | --- | --- |
| `num_images` | 1–16; default 4 | 1–16; default 4 |
| `steps` | 1–512; default 256 | 1–200; default 100 |
| `seed` | Optional integer, 0–4294967295 | Optional integer, 0–4294967295 |

Fixed seeds support repeatable requests within the same environment.
Invalid parameter values return HTTP 422. Missing model checkpoints
return HTTP 503.

### Optional local retraining

```bash
uv run --locked python train_ebm.py \
  --epochs 20 --max-images 0 --device auto

uv run --locked python train_diffusion.py \
  --epochs 30 --max-images 0 --val-images 1000 --device auto
```

Training downloads CIFAR-10 into `data/`. Checkpoints and metrics are
saved in `models/`; previews are saved in `examples/ebm/` and
`examples/diffusion/`.

### Generation quality

Diffusion samples show object-like shapes and backgrounds, but remain
blurry and sometimes distorted. EBM samples mainly show coarse,
noisy color textures; reducing energy does not guarantee recognizable
objects. These are small classroom models trained on 32x32 images.
<!-- assignment4:end -->

## Assignment 5: Reinforcement Learning for Formatted Text

I used REINFORCE to post-train the Module 9 classroom GPT, which was trained on text from *The Count of Monte Cristo*. The target format is `answer <body> end`. The reward gives partial credit for the opening and closing markers. A second training round penalizes extra markers inside the body.

On eight held-out prompts with four fixed seeds each, the base model produced 0/32 replies in the strict format. After RL post-training, 20/32 replies (62.5%) passed. This measures format compliance, not factual accuracy.

Run the API from the repository root:

```bash
docker build -t sps-genai-a5 .
docker run --rm -p 127.0.0.1:8007:80 sps-genai-a5
```

From another terminal, send a request:

```bash
curl -sS -X POST 'http://127.0.0.1:8007/generate-text/rl' \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"who is the count","seed":4200}'
```

Example response from the tested container:

```json
{"reply":"answer the almost way gladly end","seed":4200,"format_ok":true,"clean_ok":true}
```

The seed is optional. The API samples up to 12 new words and stops if the model generates `end`. It returns the sampled reply even when the format fails. `format_ok` checks for the opening marker, a body word, and the closing marker. `clean_ok` also requires each marker to appear exactly once.

Training: `train_gpt_base.ipynb` and `gpt_format_rl.py`. The API loads `models/monte_cristo_gpt_rl.pt` without retraining. All 32 before-and-after samples are in `examples/gpt_rl/heldout_results.json`.