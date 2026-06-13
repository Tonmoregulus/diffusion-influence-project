# Influence Functions for Diffusion Models

This repository is adapted from the research code for
**Influence Functions for Scalable Data Attribution in Diffusion Models**.

Our course project studies whether second-order curvature information is necessary
for diffusion-model data attribution. In addition to the original global K-FAC
influence baseline, this version includes:

- Hessian-free gradient similarity
- Time-factorized K-FAC influence
- Time-factorized gradient similarity

The commands below reproduce the lightweight local experiment used in our report.
They are designed for a Mac / CPU-friendly setup, so the dataset size, training
steps, number of retrained models, and K-FAC samples are much smaller than the
original paper-scale benchmark.

## Setup

Use Python 3.11.

```bash
conda create -n diffusion-influence python=3.11 -y
conda activate diffusion-influence

python -m pip install --upgrade pip setuptools wheel
pip install -e .
pip install 'huggingface_hub<0.26'
```

The `huggingface_hub<0.26` pin is needed because `diffusers==0.27.2` expects the
older `cached_download` API.

For local runs, use a project-local Hugging Face cache:

```bash
export HF_HOME=./.hf_cache
export HF_DATASETS_CACHE=./.hf_cache/datasets
export TRANSFORMERS_CACHE=./.hf_cache/transformers
```

Define output directories:

```bash
export PROJECT_OUTPUT_DIR=outputs_local
export MODEL_TRAIN_OUTPUT_DIR=$PROJECT_OUTPUT_DIR/DatasetType.cifar2/idx_train-0
```

## Lightweight Local Experiment

### 1. Generate LDS Indices

```bash
python scripts/generate_retrain_idxs.py \
  dataset_name=cifar2 \
  seed=0 \
  retrain_subsample_size=256 \
  core_subsample_size=512 \
  num_validation_subsamples=32 \
  num_subsampled_datasets=8 \
  data_cache_dir=./.hf_cache/datasets \
  idxs_save_path=$PROJECT_OUTPUT_DIR/idxs/DatasetType.cifar2 \
  hydra.run.dir=$PROJECT_OUTPUT_DIR/idxs/DatasetType.cifar2
```

This creates:

```text
outputs_local/idxs/DatasetType.cifar2/idx_train.csv
outputs_local/idxs/DatasetType.cifar2/idx_val.csv
outputs_local/idxs/DatasetType.cifar2/retrain/sub_idx_0.csv
...
outputs_local/idxs/DatasetType.cifar2/retrain/sub_idx_7.csv
```

### 2. Train the Core Diffusion Model

Training-time evaluation is disabled because the attribution experiments only need
the final saved pipeline.

```bash
accelerate launch scripts/train_unconditional.py \
  --config-name cifar2_ddpm \
  seed=0 \
  num_training_iter=1500 \
  eval_frequency=500 \
  checkpoint_frequency=500 \
  run_eval_during_training=False \
  data.examples_idxs_path=$PROJECT_OUTPUT_DIR/idxs/DatasetType.cifar2/idx_train.csv \
  hydra.run.dir=$MODEL_TRAIN_OUTPUT_DIR \
  wandb.mode=offline \
  dataloader.train_batch_size=16 \
  dataloader.eval_batch_size=16 \
  dataloader.num_workers=0 \
  dataloader.persistent_workers=False \
  dataloader.pin_memory=False \
  'log_loss_at_timesteps=[10,100,500]'
```

The trained model is saved at:

```text
outputs_local/DatasetType.cifar2/idx_train-0/pipeline
```

### 3. Generate Query Samples

```bash
python scripts/sample_unconditional.py \
  seed=0 \
  pretrained_pipeline_path=$MODEL_TRAIN_OUTPUT_DIR/pipeline \
  num_samples_to_generate=32 \
  batch_size=8 \
  sampling_method=DDPM \
  num_inference_steps=100 \
  hydra.run.dir=$MODEL_TRAIN_OUTPUT_DIR/ddpm_samples
```

### 4. Train Retrained Models

```bash
for SUBIDX in 0 1 2 3 4 5 6 7; do
  accelerate launch scripts/train_unconditional.py \
    --config-name cifar2_ddpm \
    seed=0 \
    num_training_iter=800 \
    eval_frequency=400 \
    checkpoint_frequency=400 \
    run_eval_during_training=False \
    data.examples_idxs_path=$PROJECT_OUTPUT_DIR/idxs/DatasetType.cifar2/retrain/sub_idx_$SUBIDX.csv \
    hydra.run.dir=$PROJECT_OUTPUT_DIR/DatasetType.cifar2/subidx$SUBIDX-0 \
    wandb.mode=offline \
    dataloader.train_batch_size=16 \
    dataloader.eval_batch_size=16 \
    dataloader.num_workers=0 \
    dataloader.persistent_workers=False \
    dataloader.pin_memory=False \
    'log_loss_at_timesteps=[10,100,500]'
done
```

### 5. Compute Measurement Values

Core model:

```bash
python scripts/compute_measure_function.py \
  seed=0 \
  pretrained_model_dir_path=$MODEL_TRAIN_OUTPUT_DIR/pipeline/unet \
  pretrained_model_config_path=$MODEL_TRAIN_OUTPUT_DIR/.hydra/config.yaml \
  samples_dir_path=$MODEL_TRAIN_OUTPUT_DIR/ddpm_samples \
  batch_size=8 \
  dataset_name=cifar2 \
  num_samples_for_measurement=8 \
  measurement=LOSS \
  hydra.run.dir=$PROJECT_OUTPUT_DIR/measurements/DatasetType.cifar2/ddpm_samples_MeasurementType.LOSS_measurement/idx_train-0
```

Retrained models:

```bash
for SUBIDX in 0 1 2 3 4 5 6 7; do
  python scripts/compute_measure_function.py \
    seed=0 \
    pretrained_model_dir_path=$PROJECT_OUTPUT_DIR/DatasetType.cifar2/subidx$SUBIDX-0/pipeline/unet \
    pretrained_model_config_path=$PROJECT_OUTPUT_DIR/DatasetType.cifar2/subidx$SUBIDX-0/.hydra/config.yaml \
    samples_dir_path=$MODEL_TRAIN_OUTPUT_DIR/ddpm_samples \
    batch_size=8 \
    dataset_name=cifar2 \
    num_samples_for_measurement=8 \
    measurement=LOSS \
    hydra.run.dir=$PROJECT_OUTPUT_DIR/measurements/DatasetType.cifar2/ddpm_samples_MeasurementType.LOSS_measurement/subidx$SUBIDX-0
done
```

## Influence Methods

All methods write an attribution matrix:

```text
influence_scores.npy
```

with shape:

```text
[num_query_samples, num_train_examples] = [32, 512]
```

### Method 1: Global K-FAC Influence

```bash
python scripts/compute_influence.py \
  --config-name compute_influence_default \
  seed=0 \
  preconditioner=kfac \
  measurement=LOSS \
  kfac.num_samples_for_loss=4 \
  kfac.correct_eigenvalues=False \
  kfac.use_progressbar=True \
  kfac.damping=1e-6 \
  kfac_dataloader.train_batch_size=16 \
  kfac_dataloader.eval_batch_size=16 \
  kfac_dataloader.num_workers=0 \
  kfac_dataloader.persistent_workers=False \
  kfac_dataloader.pin_memory=False \
  cache_inverse_kfac=False \
  cached_inverse_kfac_path=null \
  num_samples_for_loss_scoring=4 \
  num_samples_for_measurement_scoring=4 \
  num_loss_batch_aggregations=1 \
  num_measurement_batch_aggregations=1 \
  cache_query_gradients=True \
  query_batch_size=1 \
  train_batch_size=4 \
  outer_is_query_in_score_loop=False \
  pretrained_model_dir_path=$MODEL_TRAIN_OUTPUT_DIR/pipeline/unet \
  pretrained_model_config_path=$MODEL_TRAIN_OUTPUT_DIR/.hydra/config.yaml \
  samples_dir_path=$MODEL_TRAIN_OUTPUT_DIR/ddpm_samples \
  hydra.run.dir=$MODEL_TRAIN_OUTPUT_DIR/influence_global_kfac
```

LDS:

```bash
python scripts/lds_score.py \
  --config-name compute_lds_score_default \
  dataset=cifar2 \
  num_seeds=1 \
  num_retrained_models=8 \
  retrained_model_idxs_dir=$PROJECT_OUTPUT_DIR/idxs/DatasetType.cifar2/retrain \
  measurement_dir=$PROJECT_OUTPUT_DIR/measurements/DatasetType.cifar2/ddpm_samples_MeasurementType.LOSS_measurement \
  train_model_idxs_path=$PROJECT_OUTPUT_DIR/idxs/DatasetType.cifar2/idx_train.csv \
  influence_path=$MODEL_TRAIN_OUTPUT_DIR/influence_global_kfac/influence_scores.npy \
  hydra.run.dir=$MODEL_TRAIN_OUTPUT_DIR/lds_global_kfac
```

### Method 2: Hessian-Free Gradient Similarity

```bash
python scripts/compute_influence.py \
  --config-name compute_influence_default \
  seed=0 \
  preconditioner=identity \
  measurement=LOSS \
  kfac.num_samples_for_loss=1 \
  cache_inverse_kfac=False \
  cached_inverse_kfac_path=null \
  num_samples_for_loss_scoring=4 \
  num_samples_for_measurement_scoring=4 \
  num_loss_batch_aggregations=1 \
  num_measurement_batch_aggregations=1 \
  cache_query_gradients=True \
  query_batch_size=1 \
  train_batch_size=4 \
  outer_is_query_in_score_loop=False \
  pretrained_model_dir_path=$MODEL_TRAIN_OUTPUT_DIR/pipeline/unet \
  pretrained_model_config_path=$MODEL_TRAIN_OUTPUT_DIR/.hydra/config.yaml \
  samples_dir_path=$MODEL_TRAIN_OUTPUT_DIR/ddpm_samples \
  hydra.run.dir=$MODEL_TRAIN_OUTPUT_DIR/influence_gradient_similarity
```

LDS:

```bash
python scripts/lds_score.py \
  --config-name compute_lds_score_default \
  dataset=cifar2 \
  num_seeds=1 \
  num_retrained_models=8 \
  retrained_model_idxs_dir=$PROJECT_OUTPUT_DIR/idxs/DatasetType.cifar2/retrain \
  measurement_dir=$PROJECT_OUTPUT_DIR/measurements/DatasetType.cifar2/ddpm_samples_MeasurementType.LOSS_measurement \
  train_model_idxs_path=$PROJECT_OUTPUT_DIR/idxs/DatasetType.cifar2/idx_train.csv \
  influence_path=$MODEL_TRAIN_OUTPUT_DIR/influence_gradient_similarity/influence_scores.npy \
  hydra.run.dir=$MODEL_TRAIN_OUTPUT_DIR/lds_gradient_similarity
```

### Method 3: Time-Factorized K-FAC Influence

```bash
python scripts/compute_influence.py \
  --config-name compute_influence_default \
  seed=0 \
  influence_method=time_factorized \
  preconditioner=kfac \
  measurement=LOSS \
  'time_factorized_timesteps=[100,500]' \
  'time_factorized_weights=[0.5,0.5]' \
  kfac.num_samples_for_loss=2 \
  kfac.correct_eigenvalues=False \
  kfac.use_progressbar=True \
  kfac.damping=1e-6 \
  kfac_dataloader.train_batch_size=16 \
  kfac_dataloader.eval_batch_size=16 \
  kfac_dataloader.num_workers=0 \
  kfac_dataloader.persistent_workers=False \
  kfac_dataloader.pin_memory=False \
  cache_inverse_kfac=False \
  cached_inverse_kfac_path=null \
  cache_timewise_inverse_kfac=False \
  timewise_cached_inverse_kfac_dir=null \
  num_samples_for_loss_scoring=2 \
  num_samples_for_measurement_scoring=2 \
  num_loss_batch_aggregations=1 \
  num_measurement_batch_aggregations=1 \
  cache_query_gradients=True \
  query_batch_size=1 \
  train_batch_size=4 \
  outer_is_query_in_score_loop=False \
  pretrained_model_dir_path=$MODEL_TRAIN_OUTPUT_DIR/pipeline/unet \
  pretrained_model_config_path=$MODEL_TRAIN_OUTPUT_DIR/.hydra/config.yaml \
  samples_dir_path=$MODEL_TRAIN_OUTPUT_DIR/ddpm_samples \
  hydra.run.dir=$MODEL_TRAIN_OUTPUT_DIR/influence_time_factorized_kfac_t100_500
```

LDS:

```bash
python scripts/lds_score.py \
  --config-name compute_lds_score_default \
  dataset=cifar2 \
  num_seeds=1 \
  num_retrained_models=8 \
  retrained_model_idxs_dir=$PROJECT_OUTPUT_DIR/idxs/DatasetType.cifar2/retrain \
  measurement_dir=$PROJECT_OUTPUT_DIR/measurements/DatasetType.cifar2/ddpm_samples_MeasurementType.LOSS_measurement \
  train_model_idxs_path=$PROJECT_OUTPUT_DIR/idxs/DatasetType.cifar2/idx_train.csv \
  influence_path=$MODEL_TRAIN_OUTPUT_DIR/influence_time_factorized_kfac_t100_500/influence_scores.npy \
  hydra.run.dir=$MODEL_TRAIN_OUTPUT_DIR/lds_time_factorized_kfac_t100_500
```

### Method 4: Time-Factorized Gradient Similarity

```bash
python scripts/compute_influence.py \
  --config-name compute_influence_default \
  seed=0 \
  influence_method=time_factorized \
  preconditioner=identity \
  measurement=LOSS \
  'time_factorized_timesteps=[100,500,900]' \
  'time_factorized_weights=[0.3333333333,0.3333333333,0.3333333334]' \
  kfac.num_samples_for_loss=1 \
  cache_inverse_kfac=False \
  cached_inverse_kfac_path=null \
  cache_timewise_inverse_kfac=False \
  timewise_cached_inverse_kfac_dir=null \
  num_samples_for_loss_scoring=4 \
  num_samples_for_measurement_scoring=4 \
  num_loss_batch_aggregations=1 \
  num_measurement_batch_aggregations=1 \
  cache_query_gradients=True \
  query_batch_size=1 \
  train_batch_size=4 \
  outer_is_query_in_score_loop=False \
  pretrained_model_dir_path=$MODEL_TRAIN_OUTPUT_DIR/pipeline/unet \
  pretrained_model_config_path=$MODEL_TRAIN_OUTPUT_DIR/.hydra/config.yaml \
  samples_dir_path=$MODEL_TRAIN_OUTPUT_DIR/ddpm_samples \
  hydra.run.dir=$MODEL_TRAIN_OUTPUT_DIR/influence_time_factorized_identity_t100_500_900
```

LDS:

```bash
python scripts/lds_score.py \
  --config-name compute_lds_score_default \
  dataset=cifar2 \
  num_seeds=1 \
  num_retrained_models=8 \
  retrained_model_idxs_dir=$PROJECT_OUTPUT_DIR/idxs/DatasetType.cifar2/retrain \
  measurement_dir=$PROJECT_OUTPUT_DIR/measurements/DatasetType.cifar2/ddpm_samples_MeasurementType.LOSS_measurement \
  train_model_idxs_path=$PROJECT_OUTPUT_DIR/idxs/DatasetType.cifar2/idx_train.csv \
  influence_path=$MODEL_TRAIN_OUTPUT_DIR/influence_time_factorized_identity_t100_500_900/influence_scores.npy \
  hydra.run.dir=$MODEL_TRAIN_OUTPUT_DIR/lds_time_factorized_identity_t100_500_900
```

## Local Results

Small-scale LDS results from our local Mac run:

| Method | Curvature correction | Timesteps | LDS rank correlation mean | SE |
|---|---|---:|---:|---:|
| Global K-FAC | K-FAC inverse GGN | - | 0.0179 | 0.0679 |
| Gradient similarity | none | - | 0.1250 | 0.0769 |
| Time-factorized K-FAC | timestep-wise K-FAC inverse GGN | [100, 500] | -0.0885 | 0.0872 |
| Time-factorized identity | none | [100, 500, 900] | 0.0588 | 0.0628 |

These numbers should be interpreted as a lightweight local comparison rather than a
large-scale benchmark. The LDS estimates are noisy because only 8 retrained subsets
and 1 seed per subset were used.

## Top-20 Influential Sample Overlap

Average overlap between the top-20 positive influential training samples, averaged
over 32 query samples:

| Method A | Method B | Avg. overlap / 20 | Fraction |
|---|---|---:|---:|
| Global K-FAC | Gradient similarity | 0.938 | 0.047 |
| Global K-FAC | Time-factorized K-FAC | 3.375 | 0.169 |
| Global K-FAC | Time-factorized identity | 1.594 | 0.080 |
| Gradient similarity | Time-factorized K-FAC | 1.062 | 0.053 |
| Gradient similarity | Time-factorized identity | 1.844 | 0.092 |
| Time-factorized K-FAC | Time-factorized identity | 2.531 | 0.127 |

For reference, the random expected overlap is approximately:

```text
20 * 20 / 512 = 0.78
```

## Notes

- `Across seeds` LDS statistics are `NaN` in this setup because `num_seeds=1`.
- Training-time evaluation is disabled with `run_eval_during_training=False` to
  avoid expensive ELBO computation during local training.
- Inverse K-FAC disk caching is disabled because the installed `curvlinops`
  version exposes K-FAC inversion through `kfac_ggn.inverse(...)` rather than the
  older `KFACInverseLinearOperator` class.

## Citation

If you use the original influence-function code, please cite:

```bibtex
@inproceedings{
    mlodozeniec2025influence,
    title={Influence Functions for Scalable Data Attribution in Diffusion Models},
    author={Bruno Kacper Mlodozeniec and Runa Eschenhagen and Juhan Bae and Alexander Immer and David Krueger and Richard E. Turner},
    booktitle={The Thirteenth International Conference on Learning Representations},
    year={2025},
    url={https://arxiv.org/abs/2410.13850},
}
```
