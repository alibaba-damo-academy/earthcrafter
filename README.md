<h1 align="center">EarthCrafter: Scalable 3D Earth Generation via Dual-Sparse Latent Diffusion[AAAI Oral]</h1>
<p align="center"><a href="https://arxiv.org/abs/2507.16535"><img src='https://img.shields.io/badge/arXiv-Paper-red?logo=arxiv&logoColor=white' alt='arXiv'></a>
<a href='https://whiteinblue.github.io/earthcrafter/'><img src='https://img.shields.io/badge/Project_Page-Website-green?logo=googlechrome&logoColor=white' alt='Project Page'></a>
</p>
<p align="center"><img src="earthcrafter_assets/teaser.png" width="100%"></p>

### Abstract
<span style="font-size: 12px; font-weight: 700;">
Despite the remarkable developments achieved by recent 3D generation works, scaling these methods to geographic extents, such as modeling thousands of square kilometers of Earth’s surface, remains an open challenge.
We address this through a dual innovation in data infrastructure and model architecture.
First, we introduce Aerial-Earth3D, the largest 3D aerial dataset to date, consisting of 50k curated scenes (each measuring 600m$\times$600m) captured across the U.S. mainland, comprising 45M multi-view Google Earth frames.
Each scene provides pose-annotated multi-view images, depth maps, normals, semantic segmentation, and camera poses, with explicit quality control to ensure terrain diversity.
Building on this foundation, we propose EarthCrafter, a tailored framework for large-scale 3D Earth generation via sparse-decoupled latent diffusion. Our architecture separates structural and textural generation:
1) Dual sparse 3D-VAEs compress high-resolution geometric voxels and textural 2D Gaussian Splats (2DGS) into compact latent spaces, largely alleviating the costly computation suffering from vast geographic scales while preserving critical information. 
2) We propose condition-aware flow matching models trained on mixed inputs (semantics, images, or neither) to flexibly model latent geometry and texture features independently.
Extensive experiments demonstrate that EarthCrafter performs substantially better in extremely large-scale generation.
The framework further supports versatile applications, from semantic-guided urban layout generation to unconditional terrain synthesis, while maintaining geographic plausibility through our rich data priors from Aerial-Earth3D.


***Check out our [Project Page](https://whiteinblue.github.io/earthcrafter/) for more DataSet and Generation results!***


### TODO List
- [x] Inferencing and Training codes 
- [-] Data overall preparation pipeline and Dataset

<!-- Installation -->
## 📦 Installation
- **Env**: basic environment creation 
  - conda create -n earthcrafter python=3.10
  - pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
  - pip install -r requirements.txt
  - pip install diso --no-build-isolation
  - **Note**: No module named 'torch', please add --no-build-isolation at end of pip command
- **Fvdb**: [Fvdb installation](https://github.com/AcademySoftwareFoundation/openvdb/tree/feature/fvdb/fvdb#installing-fvdb)
  - git checkout tag of 0.2.0 # if face build issue, you can refer Xcube Project
  - pip install -e ./
  - this need to clone several git projects, if failed, please clone each by hand
- **Nvdiffrast**:  
  - git clone https://github.com/NVlabs/nvdiffrast
  - pip install -e ./
- **Torch3D**: 
  - git clone https://github.com/facebookresearch/pytorch3d.git
  - cd pytorch3d && pip install -e ./
- **GSplat**: 
  - pip install gsplat==1.4.0
  - git clone https://github.com/nerfstudio-project/gsplat.git --recursive
  - cd gsplat && pip install -e ./

<!-- Pretrained Models -->
## 🤖 Pretrained Models
We upload models to hugging face [projects](https://huggingface.co/Alibaba-DAMO-Academy/EarthCrafter/tree/main). Download place the checkpoints under the `checkpoints/` directory.

| Model     | Description                         | Download                                                                                               |
|-----------|-------------------------------------|--------------------------------------------------------------------------------------------------------|
| StructCFM | Coarse stage of geometry generation | [Download](https://huggingface.co/Alibaba-DAMO-Academy/EarthCrafter/resolve/main/structcoarse_flow.pt) |
| StructLFM | Refine stage of geometry generation | [Download](https://huggingface.co/Alibaba-DAMO-Academy/EarthCrafter/resolve/main/structrefine_flow.pt)|
| StructVAE | Voxel variational autoencoder       | [Download](https://huggingface.co/Alibaba-DAMO-Academy/EarthCrafter/resolve/main/struct_vae/struct_vae.pt)|
| TexFM     | 2DGS texture generation flow model  | [Download](https://huggingface.co/Alibaba-DAMO-Academy/EarthCrafter/resolve/main/tex_flow.pt)|
| TexVAE    | 2DGS texture variational autoencoder| [Download](https://huggingface.co/Alibaba-DAMO-Academy/EarthCrafter/resolve/main/tex_vae/tex_vae.pt)|

### Checkpoint layout

Download models to the `checkpoints/` directory and organize paths as follows:

```text
checkpoints/struct_vae/struct_vae.pt
checkpoints/tex_vae/tex_vae.pt
checkpoints/structcoarse_flow.pt
checkpoints/structrefine_flow.pt
checkpoints/tex_flow.pt
```

## 💡 Inference

### 1) Semantic condition generation
```bash
python -u inference_semantic.py configs/test/overall_inference_pipe.yaml
```

### 2) RGB-D condition generation
```bash
python -u inference_rgbd.py configs/test/overall_inference_pipe.yaml
```

### 3) Infinite generation
```bash
python -u inference_infinite_world.py configs/test/overall_inference_inf_pipe.yaml
```

### 4) Un-conditioned generation
```bash
python -u inference_empty.py configs/test/overall_inference_pipe.yaml
```

> **Note**
> Generation results from *Empty Condition* are not very stable; cherry-picking may be required.

## 🏋️‍♂️ Training

### TexVAE (8 GPUs)
```bash
accelerate launch --num_processes=8 train_vae.py configs/train/texture_vae.yaml
```

### StructVAE (8 GPUs)
```bash
accelerate launch --num_processes=8 train_struct_vae.py configs/train/struct_vae.yaml
```

#### Following warnings can be ignored at initial training steps
```text
[dense_filter]Warning5: employ min sampling, As Activate num:0  is smaller than min activate num:50
Warning5:up_level_idx:2  input_voxel_len:0.0222   voxel num:39968  src act-num:0   sample act-num:3996
```

### Obtain mean and std of latents (from the above VAEs)
1. Set `pretrained_path` in the config file.
2. Run the following commands separately:

```bash
accelerate launch --num_processes=8 tex_latent_statistics.py configs/train/texture_vae.yaml
accelerate launch --num_processes=8 struct_latent_stastistics.py configs/train/struct_vae.yaml
```

### TexFlow (8 GPUs)
```bash
accelerate launch --num_processes=8 train_texture_flow.py configs/train/tex_flow.yaml
```

### Struct-CoarseFlow (8 GPUs)
```bash
accelerate launch --num_processes=8 train_struct_coarse_flow.py configs/train/struct_coarse_flow.yaml
```

### Struct-RefineFlow (8 GPUs)
```bash
accelerate launch --num_processes=8 train_struct_refine_flow.py configs/train/struct_refine_flow.yam
```

### Multi-node / Multi-GPU training
Use the script below to train with **4 nodes × 8 GPUs** (most models are trained with **32 GPUs**):
```bash
bash ./multi_run.sh 4 train_texflow_tmp train_texture_flow.py configs/train/tex_flow.yaml
```

## Quantitative Comparison
Following **CityDreamer**, we compute **FID** and **KID** using **15k images** sampled from the validation set under **semantic conditions**.

| Method       |  FID |   KID |
|--------------|-----:|------:|
| CityDreamer  | 97.3 | 0.096 |
| GaussianCity | 86.9 | 0.090 |
| Ours         | 69.5 | 0.061 |


<!-- =================== -->
<!-- License Section     -->
<!-- =================== -->

## ⚖️ License

EarthCrafter models and the majority of the code are licensed under the [MIT License](LICENSE).

> **Note**
> The following submodules may have different licenses (e.g., Fvdb, Nvdiffrast, InstantNGP, Torch3D, Gsplat).


<!-- =================== -->
<!-- Acknowledgements    -->
<!-- =================== -->

## 🙏 Thanks

Our code is based on **Trellis 1** and **Xcube**. Thanks to these excellent open-source works.


<!-- Citation -->
## 📜 Citation

If you find this work helpful, please consider citing our paper:

```bibtex
@article{liu2025earthcrafter,
  title={Earthcrafter: Scalable 3d earth generation via dual-sparse latent diffusion},
  author={Liu, Shang and Cao, Chenjie and Yu, Chaohui and Qian, Wen and Wang, Jing and Wang, Fan},
  journal={arXiv preprint arXiv:2507.16535},
  year={2025}
}
```

## Notice & Suggestions

### Notice

We’re currently busy with other online projects, and we apologize for the delay in releasing the code. It has been a long time since we last worked on this repository, so we have reformatted and reorganized the code and environments as carefully as possible; however, some issues may still remain. If you encounter any problems, please open an issue—we will address them as soon as possible. We also welcome suggestions to help improve the stability of this project.

### Suggestions for Improving Generation Quality

If you plan to improve generation quality based on our data and method, here are some practical suggestions:

1. **Mesh Quality Matters**
   - The Scene-Mesh exported from Instant-NGP is often coarse/irregular (especially for tall buildings).
   - Refining the provided rough meshes (mesh refinement) should improve generation quality.

2. **Simplify the Pipeline**
   - We explored a lightweight base-feature (Flux) generation route, but the voxel geometry resolution is relatively high, making the pipeline long. Relaxing geometry requirements may simplify the pipeline.
   - Chaining multiple models requires:
     - strong performance for each individual model, and
     - mitigation of the **distribution gap** between the previous stage’s generated outputs and the next stage’s training data.
   - To improve robustness, we inject **controlled perturbations/noise** into later-stage training data. This improves overall **generalization**, though it may not always maximize single-stage performance.

3. **Unify Structure/Texture via GS Parameters**
   - We reconstructed each scene as 2D Gaussian Splats (2DGS) from the initial Scene-Mesh and obtained high-quality per-scene GS parameters.
   - If the VAE takes **3D/2D GS parameters** as input (instead of only base features, or mixed features), you may be able to merge the texture-VAE and structure-VAE, simplifying the pipeline and improving results.

4. **Condition Result Ranking**
   - Current quality: **RGBD Condition > Semantic Condition > Empty Condition**
   - **RGBD**
     - Requires accurate depth and pose.
     - We tried VGGT depth, but depth consistency/scale alignment issues hurt results.
     - If you can provide reliable depth (e.g., LiDAR) and pose, or train with VGGT depth, RGBD generalization may improve significantly.
   - **Semantic**
     - Does not require strict alignment and usually generalizes better.
   - **Empty**
     - Generally weak; consider a CityDreamer-like approach: generate a semantic map unconditionally first, then apply the semantic-conditioned pipeline.

5. **Data Imbalance**
   - The dataset distribution is imperfect: tall buildings are relatively rare, and their geometry quality is often worse.

6. **Potential Overfitting**
   - Most models were trained for ~200k steps.
   - Visual inspection suggests some overfitting; smaller models and/or early stopping may yield better performance.
