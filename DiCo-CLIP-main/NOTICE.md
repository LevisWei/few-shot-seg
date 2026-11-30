# Upstream code

DiCo-CLIP includes adapted code from the following research implementations:

- Wang et al., *Rethinking Prior Information Generation with CLIP for Few-Shot Segmentation*, CVPR 2024: <https://arxiv.org/abs/2405.08458>.
- HDMNet: <https://github.com/Pbihao/HDMNet>.
- BAM: <https://github.com/chunbolang/BAM>.
- PFENet: <https://github.com/dvlab-research/PFENet>.
- OpenAI CLIP: <https://github.com/openai/CLIP>.
- pytorch-grad-cam: <https://github.com/jacobgil/pytorch-grad-cam>.

The local CLIP and GradCAM modules retain modifications for intermediate visual features, attention extraction, and text-conditioned CAM generation. This naming change does not transfer authorship of the underlying implementations. Existing source attributions are retained.
