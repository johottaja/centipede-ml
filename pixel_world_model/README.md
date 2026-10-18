# Joint latent world model

Launch the independent experiment with:

```sh
uv run python -m pixel_world_model
```

The two tabs are **Data collection** and **Dynamics training**. The root `main.py` RL launcher is unchanged.

The encoder and action-conditioned dynamics predictor now train together. There is no VAE, decoder, reconstruction objective, KL loss, frozen representation, or latent cache. This is a precursor to an action-conditioned JEPA: masking and a transformer are future work.

## Collect complete episodes

Use a saved C51 policy and a new, empty dataset directory:

```sh
uv run python -m pixel_world_model collect --policy-model models/dqn_centipede --dataset pixel_world_model/data/joint --episodes 500 --validation-episodes 50
```

Collection assigns approximately equal numbers of three behaviors within each split: greedy C51, exploratory C51 (default 30% independently random actions), and persistent random actions held for 1–8 agent steps. Skilled play supplies longer-lived game states; exploration broadens action/state coverage; persistent actions supply sustained interventions. These defaults are an initial coverage strategy, not a guarantee of optimal data.

Four spawned CPU workers simulate/render/write trajectories while C51 inference is batched centrally on the selected device. One worker uses serial collection. Episode-specific random streams make behavior independent of worker scheduling. Seeds and train/validation assignments are fixed before play. Default collection is 500 episodes, 50 held out, with a safety cap of 10,000 agent steps per episode.

All transitions and complete frame histories are retained in uint8 `.npy` shards. Metadata records episode seeds, behavior modes, split, end reason, preprocessing, and policy path; transitions store actions and distinct terminated/truncated flags. Safety caps and cancelled episodes are bounded by their recorded episode ranges. No training window crosses a reset. A cancelled collection preserves partial data; if necessary, its last episode is reassigned to retain both splits. At least two recorded episodes are required to finish a usable collection.

Inputs remain 128×128 grayscale with four stacked frames and four game frames per action. Resolution is configurable. Later JEPA masking, longer temporal contexts, and multi-step objectives can reuse these stored trajectories. A future change to color or temporal capture rate would require new data.

Existing version-2 datasets are supported. Their old `sampled_indices` are ignored: all stored transitions become eligible. Missing legacy behavior metadata is labeled `unknown`; legacy combined terminal flags still bound windows.

## Train the encoder and predictor together

```sh
uv run python -m pixel_world_model train-dynamics --dataset pixel_world_model/data/joint --dynamics-output pixel_world_model/checkpoints/joint
```

One batch samples episodes uniformly and starts uniformly within episodes. Each epoch draws as many windows as there are training starts. The default five-step prediction encodes the initial frame stack once, then rolls the latent forward under recorded actions without teacher forcing. Targets come from a stop-gradient encoder updated by exponential moving average:

```text
target = 0.99 × target + 0.01 × online
```

The prediction objective is **100% latent MSE**, averaged over valid steps and latent dimensions. Separate variance and covariance penalties discourage collapse:

```text
total = latent_MSE + 1.0 × variance_penalty + 0.04 × covariance_penalty
```

Variance uses a per-dimension standard-deviation floor of 1, with epsilon 1e-4. Covariance penalizes off-diagonal feature covariance, normalized by latent dimension. Both are calculated across initial online embeddings in the batch. Batches must contain at least two windows; a singleton epoch tail is merged into the preceding batch. Terminal observations remain valid prediction targets; unavailable future steps are padded and masked.

Defaults are latent dimension 256, residual predictor width 256 with three blocks, learning rate 1e-4, batch size 64, 100 epochs, and gradient clipping at 10. Existing applicable GUI preferences, such as latent dimension and device, can override these defaults. `--horizon 1` restricts training to one-step prediction; the default is 5.

The encoder receives gradients through the autoregressive predictor and regularization. The target encoder receives no optimizer gradients. EMA and regularization are stability mechanisms; their usefulness must still be evaluated on this game.

## Watch live training curves

Starting training from the GUI automatically opens the **prediction MSE** curve with a solid training running mean and dashed validation line. Epoch/update counts, throughput, total objective, regularization, latent standard deviation, and fraction of dimensions below the variance target are available during training.

Validation uses every held-out transition as a deterministic start. It reports masked autoregressive MSE, persistence-baseline MSE, and shuffled-action MSE over the first 1, 5, and 15 steps. Persistence repeats the initial online latent; shuffled actions are permuted between batch windows (a singleton uses an alternative action). Equal recorded actions can make the shuffled baseline uninformative. These are cumulative rollout errors up to each horizon, not endpoint-only errors. Short windows contribute their available futures.

A low MSE alone is insufficient: check latent spread, improvement over persistence, and whether correct actions outperform shuffled ones. Latent spread diagnostics are batch statistics. There are no decoded-image previews because this model has no decoder.

For cloud training, run the metrics dashboard in another terminal:

```sh
uv run python -m pixel_world_model serve-dynamics --dynamics-output pixel_world_model/checkpoints/joint --port 8765
```

Forward the port over SSH and open `http://localhost:8765`. It binds to loopback by default, refreshes every five seconds, supports pause/manual refresh, and can start before metrics exist. It shows train/validation MSE and total objective, latent spread, and held-out baselines. It reads `metrics.jsonl` rather than loading checkpoints. `--logdir` can select a run directory or its `tensorboard` subdirectory.

TensorBoard is also available:

```sh
uv run tensorboard --logdir pixel_world_model/checkpoints/joint/tensorboard --host 127.0.0.1 --port 6006
```

## Checkpoints and resume

A run contains `run_config.json`, `metrics.jsonl`, TensorBoard events, `best.pt`, `current.pt`, periodic `epoch_NNNN.pt`, and `final.pt` or `cancelled.pt`. Checkpoints contain online encoder, predictor, EMA encoder, optimizer, dataset/preprocessing identity, update cursor, sampler order, RNG states, accumulated metrics, and history. Best uses validation prediction MSE at the configured training horizon.

```sh
uv run python -m pixel_world_model train-dynamics --dataset pixel_world_model/data/joint --dynamics-output pixel_world_model/checkpoints/joint --dynamics-resume pixel_world_model/checkpoints/joint/cancelled.pt --dynamics-epochs 150
```

Epochs are a **total** budget. Resume requires the same dataset, architecture, batch size, rollout horizon, EMA, regularization, and seed. Learning rate and total epoch budget may change. Cancellation saves after the current update or validation batch; incomplete validation restarts on resume. History is restored when resuming into a new output directory.

Fresh training into an occupied output directory archives the previous run to a sibling directory before starting. Existing VAE/frozen-dynamics checkpoints cannot resume joint training; they and old datasets are preserved on disk. Legacy settings are filtered to applicable fields, with a fresh joint output path and cleared old resume setting. Removed commands (`train-vae`, image inspectors, and VAE server) fail through CLI argument validation.

CLI flags override this experiment's `settings.json`; `--settings PATH` selects another file. GUI relative paths resolve from the project directory; CLI relative paths resolve from its working directory. CPU/CUDA/MPS are supported; `auto` selects CUDA, then MPS, then CPU.

## Verification

```sh
uv run python -m unittest discover -s pixel_world_model/tests -v
uv run python -m pixel_world_model.tests.gui_smoke
```

The native GUI smoke uses temporary fixture data and settings, verifies both tabs and live curves, and exercises cancellation/resume. Unit tests cover joint gradients, EMA, collapse penalties, masks and episode boundaries, old datasets, collection modes, spawned workers, checkpoint preservation, and exact CPU resume behavior. Small smoke runs verify the pipeline, not useful learned dynamics.
