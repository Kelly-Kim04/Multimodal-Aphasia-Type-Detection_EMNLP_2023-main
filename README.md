# Multimodal Aphasia Type Detection (Custom AphasiaBank Pipeline)
This repository is a replication-focused adaptation of the EMNLP 2023 model for multimodal aphasia type detection, configured for a custom AphasiaBank-derived corpus.

Original paper: https://aclanthology.org/2023.emnlp-main.577/

## What This Repo Does
- Builds aligned multimodal samples from `cha`, `wav`, and `video` files.
- Extracts:
- text tokens from transcript content
- audio features via OpenSMILE
- pose/gesture features via MediaPipe
- Trains and evaluates:
- no-graph model (`--no-graphuse`)
- graph model with DGL speech-gesture graph encoder (`--graphuse`)
- modality ablations (text-only, audio-only, video-only, and pairwise combinations)
- Runs Group-Stratified 5-fold CV and saves metrics/predictions to `_result/`.
- Produces paper-style tables/figures from notebook workflows.

## Repository Layout
```text
dataset/
  cha/*.cha
  wav/*.wav
  video/*.mp4
  dataset_chunk50*.json
  opensmile_chunk52*_feat.npy
  pose_chunk52*_feat.npy
data_preprocessing/
  prepare_from_raw_modalities.py
  remap_to_paper4.py
modules/
  gnn_modules/
  mult_modules/
notebooks/
  model_visualizations.ipynb
_result/
  *.csv
  pred/*.csv
  history/*_history.csv
```

## Environment
Recommended tested stack:
- Python 3.10 (Conda env name example: `aphasia`)
- PyTorch 2.10
- PyTorch Lightning 2.x
- Transformers 5.x
- DGL 1.1.3 (recommended for graph mode compatibility in this repo)

Example setup:
```bash
conda create -n aphasia python=3.10 -y
conda activate aphasia
pip install --upgrade pip
pip install torch torchvision torchaudio
pip install numpy pandas tqdm opencv-python mediapipe opensmile pytorch-lightning transformers scikit-learn
pip install dgl==1.1.3
```

## 1) Build Features From Raw `cha`/`wav`/`video`
Input directory structure:
```text
dataset/
  cha/*.cha
  wav/*.wav
  video/*.mp4
```

Run preprocessing:
```bash
python data_preprocessing/prepare_from_raw_modalities.py --dataset-dir ./dataset --chunk-size 50 --steps 52
```

Outputs:
- `dataset/dataset_chunk50.json`
- `dataset/opensmile_chunk52_feat.npy`
- `dataset/pose_chunk52_feat.npy`
- `dataset/type_label_map.json`

## 2) Remap to Paper 4-Class Setup (Optional, for direct comparison)
```bash
python data_preprocessing/remap_to_paper4.py
```

Outputs:
- `dataset/dataset_chunk50_paper4.json`
- `dataset/opensmile_chunk52_paper4_feat.npy`
- `dataset/pose_chunk52_paper4_feat.npy`
- `dataset/paper4_label_map.json`

## 3) Run 5-Fold Experiments
All commands below assume paper-4 files.

### 3.1 No-Graph (Proposed Backbone Without SGGE)
```bash
for s in 0 1 2 3 4; do
  python main.py --no-graphuse --num_labels 4 --y_col paper4_label --split $s --gpu 0 \
    --data_path ./dataset/dataset_chunk50_paper4.json \
    --a_feat_path ./dataset/opensmile_chunk52_paper4_feat.npy \
    --v_feat_path ./dataset/pose_chunk52_paper4_feat.npy \
    --save nograph_paper4
done
```

### 3.2 Graph-Enabled (With SGGE / DGL)
```bash
for s in 0 1 2 3 4; do
  python main.py --graphuse --num_labels 4 --y_col paper4_label --split $s --gpu 0 \
    --data_path ./dataset/dataset_chunk50_paper4.json \
    --a_feat_path ./dataset/opensmile_chunk52_paper4_feat.npy \
    --v_feat_path ./dataset/pose_chunk52_paper4_feat.npy \
    --save graph_paper4
done
```

### 3.3 Missing-Modality Baselines
Run each baseline across 5 folds.

Text-only:
```bash
for s in 0 1 2 3 4; do
  python main.py --no-graphuse --modal t_x_x --att t_x_x --num_labels 4 --y_col paper4_label --split $s --gpu 0 \
    --data_path ./dataset/dataset_chunk50_paper4.json \
    --a_feat_path ./dataset/opensmile_chunk52_paper4_feat.npy \
    --v_feat_path ./dataset/pose_chunk52_paper4_feat.npy \
    --save baseline_text_only
done
```

Audio-only:
```bash
for s in 0 1 2 3 4; do
  python main.py --no-graphuse --modal x_a_x --att x_a_x --num_labels 4 --y_col paper4_label --split $s --gpu 0 \
    --data_path ./dataset/dataset_chunk50_paper4.json \
    --a_feat_path ./dataset/opensmile_chunk52_paper4_feat.npy \
    --v_feat_path ./dataset/pose_chunk52_paper4_feat.npy \
    --save baseline_audio_only
done
```

Video-only:
```bash
for s in 0 1 2 3 4; do
  python main.py --no-graphuse --modal x_x_v --att x_x_v --num_labels 4 --y_col paper4_label --split $s --gpu 0 \
    --data_path ./dataset/dataset_chunk50_paper4.json \
    --a_feat_path ./dataset/opensmile_chunk52_paper4_feat.npy \
    --v_feat_path ./dataset/pose_chunk52_paper4_feat.npy \
    --save baseline_video_only
done
```

Text+Audio:
```bash
for s in 0 1 2 3 4; do
  python main.py --no-graphuse --modal t_a_x --att t_a_x --num_labels 4 --y_col paper4_label --split $s --gpu 0 \
    --data_path ./dataset/dataset_chunk50_paper4.json \
    --a_feat_path ./dataset/opensmile_chunk52_paper4_feat.npy \
    --v_feat_path ./dataset/pose_chunk52_paper4_feat.npy \
    --save baseline_text_audio
done
```

Text+Video:
```bash
for s in 0 1 2 3 4; do
  python main.py --no-graphuse --modal t_x_v --att t_x_v --num_labels 4 --y_col paper4_label --split $s --gpu 0 \
    --data_path ./dataset/dataset_chunk50_paper4.json \
    --a_feat_path ./dataset/opensmile_chunk52_paper4_feat.npy \
    --v_feat_path ./dataset/pose_chunk52_paper4_feat.npy \
    --save baseline_text_video
done
```

Audio+Video:
```bash
for s in 0 1 2 3 4; do
  python main.py --no-graphuse --modal x_a_v --att x_a_v --num_labels 4 --y_col paper4_label --split $s --gpu 0 \
    --data_path ./dataset/dataset_chunk50_paper4.json \
    --a_feat_path ./dataset/opensmile_chunk52_paper4_feat.npy \
    --v_feat_path ./dataset/pose_chunk52_paper4_feat.npy \
    --save baseline_audio_video
done
```

## 4) Summarize Results
```bash
python scripts/summarize_5fold.py --result-dir _result --expected-folds 5 --out-csv _result/paper4_5fold_summary.csv
```

## 5) Paper-Style Visualizations
Open and run:
- `notebooks/model_visualizations.ipynb`

This notebook generates:
- data statistics tables
- proposed vs baseline comparison
- ablation tables
- modality impact table
- disfluency token performance figure
- gender performance table
- graph/no-graph learning curves from `_result/history/*.csv`
- class balance and subtype distribution plots
- normalized disfluency rate plots (aphasic vs control)
- disfluency rates by aphasia subtype (counts and normalized rates)
- modality and graph impact heatmap
- modality ablation heatmaps
- modality drop sensitivity charts
- feature upgrade comparisons (wav2vec + motion)
- control vs fluent (2-class) comparison

## Notes
- Graph mode requires a compatible DGL install (`dgl==1.1.3` recommended here).
- If GPU is unavailable, training falls back to CPU.
- `graphuse=False` still uses MediaPipe-derived pose features in the non-graph fusion path.
- Missing-modality baselines are handled by runtime modality masking in the current code.

## Dataset and Ethics
- Due to licensing/ethics constraints, this repo should not redistribute protected AphasiaBank raw participant data.
- The `dataset/` directory (including JSON and feature arrays) is excluded from version control to avoid sharing sensitive medical information.
- CSV results are allowed in version control; review outputs to ensure they are de-identified before pushing.
- Keep only authorized data locally and follow TalkBank data-sharing policies.

## What Gets Versioned
- Figures in `figures/` are versioned, except `model_architecture*.svg`.
- Result CSVs under `_result/` are versioned (including subfolders).
- Raw data and derived feature artifacts under `dataset/` are not versioned.

## Credit to Original Source
This project is based on the open-source implementation accompanying:

Lee, Daeun and Son, Sejung and Jeon, Hyolim and Kim, Seungbae and Han, Jinyoung.  
Learning Co-Speech Gesture for Multimodal Aphasia Type Detection.  
EMNLP 2023.

```bibtex
@inproceedings{lee2023learning,
  title={Learning Co-Speech Gesture for Multimodal Aphasia Type Detection},
  author={Lee, Daeun and Son, Sejung and Jeon, Hyolim and Kim, Seungbae and Han, Jinyoung},
  booktitle={Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing},
  pages={9287--9303},
  year={2023}
}
```
