<h1 align="center">[AAAI'27] CORE-VAD: Context-Aware Video Anomaly Detection under Label Shift</h1>

<p align="center">
  <big><b>
    <a href="https://bigjoo99.github.io/">Juhyun Park</a><sup>*</sup> &nbsp;&nbsp;
    <a href="https://giyeolkim.github.io/">Giyeol Kim</a><sup>*</sup> &nbsp;&nbsp;
    <a href="https://pailab.cau.ac.kr/#professor">Chanho Eom</a><sup>†</sup>
  </b></big>
</p>

<p align="center">
  <big>
    Graduate School of Advanced Imaging Science, Multimedia &amp; Film<br>
    Chung-Ang University, Seoul, Korea
  </big>
</p>

<p align="center">
  <small><sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Corresponding author</small>
</p>

<p align="center">
  <a href="https://perceptualai-lab.github.io/CORE-VAD/"><img src="https://img.shields.io/badge/Project-Page-0284C7?style=flat-square" alt="Project Page"></a>
  <img src="https://img.shields.io/badge/AAAI-2027-003366?style=flat-square" alt="AAAI 2027">
  <a href="https://arxiv.org/abs/2612.26062"><img src="https://img.shields.io/badge/arXiv-2612.26062-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
</p>

<!-- <hr> -->

## 🔎  Highlight
<p align="center"><img src="assets/framework.png" width="95%"></p>

- We propose **CORE-VAD**, a context-aware weakly supervised video anomaly detection (WSVAD) framework that reinterprets pre-trained MLLMs as discriminative encoders with parameter-free token pruning to distinguish context-dependent anomalies efficiently.
- We introduce **Cumulative Deviation** and a **Context-Aware MIL (CA-MIL)** loss to explicitly supervise context-dependent abnormal snippets that are frequently missed by conventional MIL objectives.
- Extensive experiments across multiple VAD benchmarks demonstrate the effectiveness and computational efficiency of **CORE-VAD** under both test-time and train-time label shift settings.


## ⚙️ Installation

### Option 1: Docker 🐳 (Recommended)
We provide a pre-built Docker image configured with Python 3.11, CUDA 12.4, and PyTorch 2.4.0 on [Docker Hub](https://hub.docker.com/r/bigjoo99/core-vad):

```bash
# Pull the Docker image
docker pull bigjoo99/core-vad:latest

# Run the container
docker run -it --gpus all -v /path/to/CORE-VAD:/workspace/CORE-VAD bigjoo99/core-vad:latest
```

### Option 2: Conda & pip
Alternatively, you can set up the environment locally using Conda (tested with Python 3.11, CUDA 12.4, and PyTorch 2.4.0):

```bash
# 1. Clone the repository
git clone https://github.com/PerceptualAI-Lab/CORE-VAD.git
cd CORE-VAD

# 2. Create and activate a Conda environment
conda create -n core-vad python=3.11 -y
conda activate core-vad

# 3. Install PyTorch 2.4.0 (CUDA 12.4)
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124

# 4. Install dependencies
pip install -r requirements.txt

# 5. Install FlashAttention-2
pip install flash-attn==2.7.4.post1 --no-build-isolation
```


## 📊 Datasets
Please download the datasets from the links below:

* CueBench Dataset
    * [Download link](https://huggingface.co/datasets/CueBench/CueBench)
* UCF-Crime Dataset
    * [Download link](https://www.crcv.ucf.edu/projects/real-world/)
* XD-Violence Dataset
    * [Download link](https://roc-ng.github.io/XD-Violence/)



## ✂️ Label-Shift Splits

CueBench defines 14 conditional anomaly classes, whose labels depend on context, and 18 absolute anomaly classes, which are consistently abnormal. We use the following split protocols to evaluate train-time and test-time label shifts. Here, *excluded* means excluded from the corresponding CORE-VAD split.


### Train-Time Label Shift ($N+A$)
For each conditional class, both normal-context and abnormal-context videos are included during training. The model is evaluated on both contexts.

```text
Train-Time Label Shift (N+A)
├── Train
│   ├── Conditional anomaly classes
│   │   ├── Normal-context videos
│   │   └── Abnormal-context videos
│   └── Absolute anomaly classes: excluded
└── Test
    └── Conditional anomaly classes
        ├── Normal-context videos
        └── Abnormal-context videos
```

### Test-Time Label Shift ($N \rightarrow A$ / $A \rightarrow N$)
For a target conditional class `C`, training uses one context and testing uses the opposite context. The other 13 conditional classes are included with both contexts during training.

```text
Test-Time Label Shift (target class C)
├── Train
│   ├── Target class C
│   │   ├── N→A: normal-context videos included
│   │   └── A→N: abnormal-context videos included
│   ├── Other conditional classes
│   │   ├── Normal-context videos
│   │   └── Abnormal-context videos
│   └── Absolute anomaly classes: excluded
└── Test
    └── Target class C
        ├── N→A: abnormal-context videos only
        └── A→N: normal-context videos only
```


## 💾 Pre-trained Weights
Please download our pre-trained checkpoints from the links below:

  * [Download link](https://drive.google.com/file/d/1VMGLaQyGktNpW6z_9tNjuUynCpkYx42g/view?usp=drive_link)



## 📖 Train
You can train **CORE-VAD** using the following command:

```bash
python train.py
```

## 📈 Test
You can evaluate the trained model using the following command:

```bash
python test.py
```

## 🙏 Acknowledgement

We thank the authors of [CueBench](https://huggingface.co/datasets/CueBench/CueBench) for providing the dataset used to evaluate video anomaly detection under label shift. We also thank the [InternVL team](https://github.com/OpenGVLab/InternVL) for releasing InternVL3, which serves as the MLLM backbone of CORE-VAD.


## 📝 Citation
```bibtex
@article{park2026core,
  title={CORE-VAD: Context-Aware Video Anomaly Detection Under Label Shift},
  author={Park, Juhyun and Kim, Giyeol and Eom, Chanho},
  journal={arXiv preprint arXiv:2612.26062},
  year={2026}
}
```
