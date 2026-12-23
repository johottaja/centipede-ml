# Action-Conditioned JEPA for Centipede

Launch the standalone GUI with:

```sh
uv run python -m jepa
```

The launcher has three tabs: **Data collection**, **JEPA training**, and **Play / Evaluate**. The root `main.py` C51 RL app remains separate and unchanged.

## Architecture (`jepa/model/`)

The world model is a full **Action-Conditioned Joint Embedding Predictive Architecture (AC-JEPA)** split into clean, single-responsibility modules:

* `jepa/model/blocks.py` — Fixed 2D sinusoidal positional embeddings, SDPA multi-head self-attention, pre-norm `TransformerBlock`, and action-conditioned `AdaLNTransformerBlock`.
* `jepa/model/masking.py` — 2D multi-block spatial mask generator (`sample_block_masks`) producing disjoint, equal-size `(context_indices, target_indices)` batches for dense ViT execution.
* `jepa/model/encoder.py` — `PatchViTEncoder` (patchifies 4-frame grayscale stacks into a 2D patch grid and encodes only visible context patches during masked training; EMA `target_encoder` encodes full unmasked observations with LayerNorm).
* `jepa/model/predictor.py` —
  * `SpatialJEPAPredictor`: narrow-bottleneck ViT predicting masked patch embeddings at $t=0$ from visible context patches + learnable mask queries.
  * `ActionDynamicsPredictor`: residual AdaLN-conditioned ViT rolling the full spatial patch grid forward autoregressively under discrete actions `0..9`.
* `jepa/model/heads.py` — Attention-pooled `TaskHeads` predicting step reward, survival/continuation probability, and discounted value from latent patch grids (detached by default so JEPA representations stay purely self-supervised).
* `jepa/model/losses.py` — Patch-wise VICReg anti-collapse penalties (variance enforced per spatial patch across the batch), masked rollout losses, and task-head losses.
* `jepa/model/model.py` — `ActionConditionedJEPA` combining all branches with cosine EMA decay scheduling and held-out rollout baselines (persistence & shuffled-action controls).
* `jepa/model/planner.py` — `CategoricalCEMPlanner` for discrete-action latent-space MPC planning (Cross-Entropy Method over imagined JEPA rollouts with warm-starting).

## 1. Collect trajectories (with rewards)

```sh
uv run python -m jepa collect \
  --policy-model models/dqn_centipede \
  --dataset jepa/data/jepa_v2 \
  --episodes 500 --validation-episodes 50
```

Collects balanced skilled C51, 30%-exploratory C51, and persistent random episodes, storing 128×128 grayscale uint8 frame shards, actions, step rewards, terminals, and truncations. Legacy v2 datasets without `rewards` remain readable (training trains JEPA + continuation head while leaving reward/value heads inactive).

## 2. Train Action-Conditioned JEPA

```sh
uv run python -m jepa train-jepa \
  --dataset jepa/data/jepa_v2 \
  --dynamics-output jepa/checkpoints/jepa \
  --precision auto --data-workers 4 --shard-cache-size 1024
```

(`train-dynamics` is kept as an alias for `train-jepa`. Add `--preload-dataset` to cache all `uint8` frames in shared RAM, and `--compile` on CUDA to compile ViT/predictor submodules with `torch.compile`. Mixed precision `--precision auto` defaults to `bf16` on CUDA/MPS and `fp32` on CPU.)

Training jointly optimizes:
* **Temporal action-conditioned JEPA MSE** over 5-step open-loop rollouts against LayerNorm EMA targets,
* **Spatial masked JEPA MSE** using 2D multi-block masking (default 50% masked, 4 blocks),
* **Patch-wise VICReg** variance + covariance regularization,
* **Detached task heads** (reward Smooth-L1, continuation BCE, discounted return value Smooth-L1).

Checkpoints (`best.pt`, `current.pt`, `epoch_NNNN.pt`, `final.pt`, `cancelled.pt`) store full RNG states including the spatial mask generator so mid-epoch cancellation and resume are bit-for-bit reproducible on CPU.

Monitor live training remotely with Streamlit or TensorBoard:

```sh
uv run python -m jepa serve-dynamics --dynamics-output jepa/checkpoints/jepa --port 8765
uv run tensorboard --logdir jepa/checkpoints/jepa/tensorboard --host 127.0.0.1 --port 6006
```

## 3. Play Centipede with JEPA + CEM planning

Watch the trained JEPA play live in a pygame window (with real-time planned action probabilities, expected return, and survival HUD):

```sh
uv run python -m jepa play \
  --play-checkpoint jepa/checkpoints/jepa/best.pt \
  --play-episodes 5 --plan-horizon 8 --plan-samples 64
```

Or run headless evaluation:

```sh
uv run python -m jepa play --headless \
  --play-checkpoint jepa/checkpoints/jepa/best.pt \
  --play-episodes 10
```

## Verification

```sh
uv run python -m unittest discover -s jepa/tests -v
uv run python -m jepa.tests.gui_smoke
```
