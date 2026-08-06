# G-CasDec: General Cascaded Decompression on GPUs

This is the source code repository for the SIGMOD '27 paper [G-CasDec: General Cascaded Decompression on GPUs](https://doi.org/10.1145/3837114).

G-CasDec is a GPU framework for cascaded decompression of lightweight columnar compression schemes.

## Prerequisites

Ubuntu 24.04 with the following libraries installed:

- CUDA Toolkit 12.9
- nvCOMP 5
- Boost
- OpenMP
- TBB
- fmt
- spdlog
- GTest
- CCache

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
# Change with nvcomp-cuda-13 for CUDA 13
sudo apt-get -y install libboost-all-dev libomp-dev libtbb-dev libfmt-dev libspdlog-dev libgtest-dev nvcomp-cuda-12 ccache clang clangd
```

For plotting:

```bash
sudo apt-get -y install python3-coverage python3-nose python3-pytest-cov ttf-mscorefonts-installer
pip install easypyplot --break-system-packages
```

## Setup

Clone the below repos next to this repo:

```bash
git clone https://github.com/Yongqi-Zhuo/FastLanesGPU.git ../FastLanesGPU
git clone https://github.com/Yongqi-Zhuo/gpu-compression.git ../gpu-compression
git clone https://github.com/cwida/FastLanes.git ../FastLanes
git clone https://github.com/maxi-k/btrblocks.git ../btrblocks

git -C ../FastLanesGPU checkout a546ad1413ece12260011ef3f0ea0e2475a5094e
git -C ../gpu-compression checkout e77b802fd7db3fb68add2c54ec5f3116b404435c
```

Download the [Public BI benchmark](https://github.com/cwida/public_bi_benchmark) CSV files into `data/public_bi/`.

The forks contain absolute SSB data paths. Before running the pipeline, replace those occurrences with the absolute path to this repo:

```bash
git -C ../FastLanesGPU grep -l '/home/yongqi/Research/casdec/CascadingDecompGPU'
git -C ../gpu-compression grep -l '/home/yongqi/Research/casdec/CascadingDecompGPU'
```

## Replicating Our Results

Run this script. You can also break it down and run the individual scripts.

```bash
./scripts/tldr.sh
```

## Citation

```bibtex
@article{zhuo2026gcasdec,
  author    = {Zhuo, Yongqi and Zeng, Xinyu and Zhang, Huanchen and Gao, Mingyu},
  title     = {G-CasDec: General Cascaded Decompression on GPUs},
  year      = {2026},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  volume    = {4},
  number    = {4},
  url       = {https://doi.org/10.1145/3837114},
  doi       = {10.1145/3837114},
  journal   = {Proc. ACM Manag. Data},
  month     = {Sep},
  articleno = {276},
  numpages  = {26}
}
```

## License

G-CasDec is licensed under the [MIT License](LICENSE); third-party licenses are in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).
