# ACT on PushT: a from-scratch reimplementation

[Results](#results) · [Inference speed](#inference-speed) · [Model](#model) ·
[Ablation](#ablation-does-the-policy-use-the-camera) · [Roadmap](#roadmap--not-yet-implemented) ·
[Setup](#setup) · [Usage](#usage) · [Repo layout](#repo-layout) · [References](#references)

Action Chunking Transformer ([Zhao et al., 2023](https://arxiv.org/abs/2304.13705)) is a generative policy for
visuomotor control: it looks at a camera image and the agent's position, and predicts the next sequence of
actions. This repo rebuilds it from scratch in PyTorch and adapts it to the PushT dataset (see [Model](#model) for what
changed from the paper).

- **ACT** is a Conditional VAE with a DETR-style transformer decoder. From the current observation (image and agent position), it predicts
  a chunk of future actions covering several timesteps (chunk size = 100) at once, instead of one action per step.
- **PushT** is a 2D task where a point agent must push a T-shaped block onto a fixed target pose (the green region).
  This repo trains on the [demos released by Diffusion Policy](https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip)
  ([Chi et al., 2023](https://arxiv.org/abs/2303.04137)) and evaluates in [gym-pusht](https://github.com/huggingface/gym-pusht).
- **Inference**: 4.04 G MACs per policy call; 4.6 ms on a laptop RTX 4060 GPU (30 ms on CPU), well within
  PushT's 10 Hz control loop (see [Inference speed](#inference-speed)).

<table>
  <tr>
    <td align="center"><img src="assets/outputs/epi72_ckpt69_exec16_max1.00_final1.00.gif" width="220"><br><sub>✅ ep 72 · train</sub></td>
    <td align="center"><img src="assets/outputs/epi158_ckpt69_exec16_max1.00_final1.00.gif" width="220"><br><sub>✅ ep 158 · held-out</sub></td>
    <td align="center"><img src="assets/outputs/epi171_ckpt69_exec16_max1.00_final1.00_seed0.gif" width="220"><br><sub>✅ ep 171 · held-out</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/outputs/epi194_ckpt69_exec16_max1.00_final1.00_seed0.gif" width="220"><br><sub>✅ ep 194 · held-out</sub></td>
    <td align="center"><img src="assets/outputs/epi198_ckpt69_exec16_max1.00_final1.00.gif" width="220"><br><sub>✅ ep 198 · held-out</sub></td>
    <td align="center"><img src="assets/outputs/epi161_ckpt69_exec16_max0.71_final0.00.gif" width="220"><br><sub>❌ ep 161 · held-out<br>peaks at 0.71 coverage, then pushes the block away</sub></td>
  </tr>
</table>

## Results

**Setup:**
The model is trained for 70 epochs on demo episodes 0–150 of the PushT dataset (see [Model](#model) for more details).
At inference, the model predicts the actions for the next 100 timesteps (the action chunk), and the first 16 of these (`EXEC_STEPS=16`) are executed open-loop, with **no temporal ensembling** (see [Roadmap](#roadmap--not-yet-implemented)).
An episode counts as a success when coverage reaches 0.95 at any step (the env's own `terminated`
signal). The next column counts episodes whose gym reward reaches 0.95 at any step; since
reward = coverage / 0.95 (clipped to 1), that corresponds to coverage ≥ ~0.90.

| Eval set                 | Episodes | Success (cov ≥ 0.95) | Reward ≥ 0.95 (cov ≥ 0.90) | Mean max coverage | Median max coverage |
|--------------------------|----------|---|---------------------------|-------------------|---------------------|
| Train demos (0–150)      | 151      | 42% (64/151) | 80% (121/151)             | 0.88              | 0.94                |
| Held-out demos (151–205) | 55       | 38% (21/55) | 58% (32/55)               | 0.75              | 0.94                |
| Random env seeds (1000–1199) | 200      | 29% (58/200) | 64% (128/200)             | 0.77              | 0.93                |
| Test seeds (2000–2199)   | 200      | 30% (59/200) | 60% (120/200)          | 0.76              | 0.93              |


### Per-episode results on the held-out set
<a href="assets/outputs/eval_exec16_heldout_151-205.png"><img src="assets/outputs/eval_exec16_heldout_151-205.png" alt="Per-episode max coverage on the held-out set" align="right" width="380"></a>

On the held-out set (i.e., episodes 151–205 of the PushT dataset), the model **nearly completes the task (cov. ≥ 0.90) in 58%** of episodes.
On average, it reaches a maximum coverage of **75%** of the target region.
The gap between the median (0.94) and the mean (0.75) suggests that most episodes nearly solve the task, and the mean is dragged down by a tail of ~10 near-zero episodes.
<br clear="right">

### Observations
- Failure modes: the policy can reach high coverage and then push the block back off the target
  (episode 161 in the rollouts at the top peaks at 0.71 and ends at 0.00); the policy has no "task done, stop" output, so it keeps acting after the block is placed.
- Train vs held-out gap: success is similar (42% vs 38%), but near-success (cov ≥ 0.90) drops from
  80% to 58% and mean max coverage from 0.88 to 0.75, so held-out failures are fewer near-misses
  and more episodes that never get going.
- Why validation loss isn't used for model selection: the CVAE's training loss sees the demo's
  actions through the encoder, while validation decodes from the prior, and MSE (or L1) against a single
  demo penalises equally valid alternative pushes. Rollout coverage is the metric that matters.
<!-- TODO: EXEC_STEPS: one line from the sweep (replanning more often vs less often result comparisons) -->

## Inference speed
Measured on a laptop: RTX 4060 Laptop GPU, Ryzen 7 7840HS (8 threads), PyTorch 2.11 + CUDA 13.0.
Batch size 1, as in rollouts; 20 warm-up calls, then 300 timed runs (CUDA synchronised). Model: 83.6 M parameters.
Code: the last cell of `rollout.ipynb`.

| What | Median (ms) | p95 (ms) |
|---|---|---|
| Model only, GPU | 4.62 | 8.11 |
| Policy call, GPU (normalise inputs → decode → actions in pixels) | 4.76 | 8.15 |
| Model only, CPU | 30.03 | 31.65 |
| Policy call, CPU | 30.30 | 31.54 |
| Env step (gym-pusht, pixel observations, no `render()`) | 1.34 | 1.55 |

Time per env step, including the policy calls (PushT runs at 10 Hz, i.e. 100 ms per step):

| | Replan every 16 steps (current) | Replan every step (needed for temporal ensembling) |
|---|---|---|
| GPU | 1.6 ms (~610 Hz) | 6.1 ms (~164 Hz) |
| CPU | 3.2 ms (~309 Hz) | 31.6 ms (~32 Hz) |

**Operation count:** one policy call is **4.04 G multiply-adds (MACs)**, i.e. 8.08 GFLOPs (1 MAC = 2 FLOPs).

| Part | What it does | Multiply-adds per call (millions of MACs) |
|---|---|---|
| ResNet18 backbone | 96×96 image → 3×3×512 feature map (9 image tokens) | 333 |
| Transformer encoder | 4 layers over 11 tokens (9 image + agent position + `z`) | 191 |
| Transformer decoder | 7 layers over the 100 action queries, cross-attending to the encoder output | 3,515 |
| Input/output projections | agent position, `z` and the 100 output actions | 0.1 |
| **Total** | | **4,039** |

Even on CPU with replanning every step, the policy runs about 3× faster than real time, so temporal
ensembling (see [Roadmap](#roadmap--not-yet-implemented)) is affordable. Preprocessing adds only 0.15–0.3 ms per call; nearly all the
time is the model. The GPU p95 tail (8 ms vs a 4.6 ms median) is typical laptop-GPU jitter.

## Model
<a href="assets/act_architecture.png"><img src="assets/act_architecture.png" alt="ACT architecture (Zhao et al., 2023, Fig. 11)" align="right" width="300"></a>

- CVAE Encoder: a transformer encoder compresses (joint position + action chunk) into a latent `z`  (training only); at inference `z` comes from the prior (zeros).
- CVAE Decoder: A ResNet18 vision backbone plus a transformer encoder-decoder ([DETR](https://arxiv.org/abs/2005.12872)-style) maps camera image + agent position + `z` to a chunk of k=100 future actions.
- Loss: MSE on actions (padded steps masked out) + β·KL (β=10). Note: the paper uses L1 here.
  <!-- TODO: one line on why MSE (or what changes with L1) once you've looked into it -->
- Training Setup: The model trains both the CVAE Encoder & Decoder to predict the next action chunk to carry out.
- Inference Setup: only the CVAE Decoder runs, as the generative half of the CVAE: it turns a latent `z` into an action chunk. It sets `z` to the prior's mean (`z = 0`) instead of sampling `z ~ N(0, I)`, so the policy outputs one deterministic, "most typical" action chunk for the given observation.

### Changes from the paper for PushT
One 96×96 input image instead of four 480×640 cameras, and a 2-DoF point agent instead of 2×7 joints; the transformer sizes match the paper (hidden_dim 512). ResNet18 downsamples by 32, so each image becomes a 3×3 feature map: **9 image tokens** for the transformer instead of 4 × 300 (15×20) = 1200 in the paper.

<sub>Figure: ACT architecture from Zhao et al., 2023 (Fig. 11); click to enlarge.</sub>
<br clear="right">

## Ablation: does the policy use the camera?
With only 9 image tokens (see [Model](#model)), the policy could in principle ignore the image and act
on the agent position alone. To test this, the same checkpoint is evaluated with every camera
frame replaced by a blank (all-zero, post-normalisation) image (`BLANK_IMG = True` in
`evaluate_model.ipynb`), same episodes, same `EXEC_STEPS=16`.

| Eval set | Image | Success (cov ≥ 0.95) | Reward ≥ 0.95 | Mean max coverage | Median max coverage |
|---|---|---|---|---|---|
| Train demos | normal | 42% (64/151) | 80% (121/151) | 0.88 | 0.94 |
| Train demos | **blank** | **0% (0/151)** | **0% (0/151)** | 0.09 | 0.01 |
| Held-out demos | normal | 38% (21/55) | 58% (32/55) | 0.75 | 0.94 |
| Held-out demos | **blank** | **0% (0/55)** | **0% (0/55)** | 0.12 | 0.04 |

Without the image, the policy never solves a single episode, even on the demos it was trained on.
The 9 image tokens are what carry the block's pose; the policy is not just replaying memorised
agent trajectories from the joint position.

![held-out, blank image](assets/outputs/eval_exec16_heldout_151-205_blankimg.png)

## Roadmap / not yet implemented
- [ ] **Temporal ensembling**: query the policy every step and average overlapping chunk
      predictions with exponential weights. Inference-only, so it reuses the current checkpoint;
      the next release will report before/after on the same test seeds.
- [ ] Optimization: also mask padded actions inside the CVAE encoder (`is_pad` as a key padding
      mask, as in the original ACT). The loss already ignores padded steps; this would only stop
      the encoder attending to them for samples near the end of an episode.
- [ ] Ablation: L1 vs MSE action loss. Train two otherwise identical runs and compare rollout
      coverage on the same held-out seeds (the paper uses L1; this implementation uses MSE).
      The paper's only justification (Sec. IV-C) is: *"We use L1 loss for reconstruction instead
      of the more common L2 loss: we noted that L1 loss leads to more precise modeling of the
      action sequence."* It reports no ablation for this, so the comparison here would be new evidence.
- [ ] **Input augmentation**: get more out of the 151 training demos (and train longer without
      overfitting) by perturbing the inputs each time a sample is loaded. Two kinds, in order of
      expected payoff:
      - *Image-only random shift/crop* (Diffusion Policy on PushT: random 84×84 crop of the 96×96
        frame, center crop at rollout). The agent position and actions stay unchanged; the few-pixel
        shift acts as noise, so the policy can't memorise exact pixel positions.
      - *Geometric augmentation with a matching trajectory* (as in some 3D-tracking work): apply the
        same transform to the image, agent position and action chunk, and drop samples that leave the
        512×512 workspace. Since the green target is fixed in the frame, a shift or rotation of the scene
        changes the task; only target-preserving transforms are valid, e.g. a mirror about the
        T-target's axis of symmetry.
<!-- Colour/sharpness jitter is low priority: the PushT renders have fixed colours and
     lighting, so there is little visual variation to be robust to. -->

## Setup
Tested with Python 3.12 and CUDA 13.0 (PyTorch build), with these versions:
```
pip install torch==2.11.0 torchvision==0.26.0 numpy==2.2.6 "zarr==2.18.7" \
            gymnasium==1.3.0 gym-pusht==0.1.6 pymunk==6.11.0 \
            matplotlib==3.11.1 imageio==2.37.4 pillow==12.3.0 pyyaml==6.0.3 \
            scipy==1.18.0 scikit-image==0.26.0
```
- `zarr` must stay on 2.x: the dataset is in zarr v2 format and the code uses the v2 API.
- `pymunk` is pinned because gym-pusht's physics (and the custom block reset in `eval_helper.py`) depends on it.
- `scipy` is only needed for the start-state analysis in `evaluate_model.ipynb`.

**Dataset:** the PushT demos released by the Diffusion Policy authors (206 episodes, 25,650 frames, ~31 MB).
From the repo root:
```
curl -L -o pusht.zip https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip
unzip -q pusht.zip && mv pusht/pusht_cchi_v7_replay.zarr . && rm -rf pusht pusht.zip
```
Or download it manually from [diffusion-policy.cs.columbia.edu/data/training/pusht.zip](https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip),
unzip it, and move `pusht/pusht_cchi_v7_replay.zarr` into the repo root. To keep it somewhere
else, set `dataset.zarr_path` in `config.yaml`.

## Usage
- **Configure:** `config.yaml` (dataset path, model and training hyperparameters)
- **Train:** `train_model.ipynb`
- **Roll out one episode / seed:** `rollout.ipynb` (saves a gif, plots path vs demo)
- **Evaluate many episodes, EXEC_STEPS sweeps:** `evaluate_model.ipynb`

## Repo layout
| Path | What |
|---|---|
| `model/` | CVAE encoder, decoder, sine embeddings, ACT policy, loss |
| `dataset_mgr/` | zarr-backed PushT dataset, data plotting helpers |
| `model_eval_helper/` | checkpoint save/load, rollout eval + plots |
| `config.yaml`, `config_parser.py` | config file and loader |
| `assets/outputs/` | gifs and plots used in this README |

## References
- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ACT), 2023: [paper](https://arxiv.org/abs/2304.13705), [code](https://github.com/tonyzhaozh/act)
- Carion et al., *End-to-End Object Detection with Transformers* (DETR), ECCV 2020: [paper](https://arxiv.org/abs/2005.12872), [code](https://github.com/facebookresearch/detr). ACT's encoder-decoder and learned query tokens follow DETR
- Chi et al., *Diffusion Policy*, 2023 (source of the PushT dataset)
- [gym-pusht](https://github.com/huggingface/gym-pusht)
