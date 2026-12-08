# SciML-Diffraction

**Physics-informed scientific machine learning for seismic diffraction separation and imaging: coupling optimal plane-wave destruction (OPWD) with deep learning**

This repository contains the code for the paper *"Physics-Informed Scientific Machine Learning for Seismic Diffraction Separation and Imaging: Coupling OPWD With Deep Learning"* (Y. Bashir, submitted to *Computers & Geosciences*).

The workflow traces three generations of diffraction separation:

1. **PWD**: classical plane-wave destruction (Fomel, 2002; Fomel et al., 2007)
2. **OPWD**: optimal plane-wave destruction, with a five-point maximally flat filter and coarse-to-fine optimal Gauss–Newton slope estimation (Bashir et al., in review)
3. **OPWD-informed SciML** (this work): a U-Net trained on a physics-based diffraction simulator, with the five-point OPWD destructor as a differentiable loss and label-free, physics-constrained adaptation to field data

Everything runs in a single Jupyter notebook in pure Python. No Madagascar installation is needed.

---

## Highlights

- **Python reimplementation of the Madagascar workflow**: one-step and two-step low-rank wave extrapolation, finite differences, PWD/OPWD slope estimation and separation, and Stolt migration/demigration.
- **Physics-based training simulator**: zero-offset sections with hyperbolic diffraction kinematics, Keller–Trorey edge diffractions (half amplitude, polarity reversal, 1/r decay outside the Fresnel zone), faults, pinch-outs, thin beds and rough interfaces. It provides exact labels for reflections, diffractions and reflection slopes.
- **OPWD-informed network**: predicts reflections, amplitude-preserving diffractions and a reflection-only slope field. The gradient of the OPWD loss is an amortized OPWD Gauss–Newton slope update.
- **Label-free adaptation**: fine-tunes the network on any target section by solving the OPWD variational separation problem, anchored to the simulator-trained solution, with simulator replay.
- **Diffraction imaging**: Stolt migration, diffraction-focusing velocity analysis and a test-time-augmentation uncertainty map.

## Results (from the manuscript)

| Test | PWD | OPWD | OPWD-informed SciML |
|---|---|---|---|
| Diffraction preservation ρ_D on held-out simulations (↑) | 0.408 | 0.413 | **0.753** |
| Reflection leakage ρ_R on held-out simulations (↓) | 0.450 | 0.440 | **0.173** |
| Focusing (varimax) of migrated diffractions, faulted synthetic | 16.9 | 20.4 | **57.6** |
| Focusing (varimax) of migrated diffractions, WR331 field line | 9.30 | 8.60 | **49.4** |

OPWD improves on PWD with statistical significance (paired Wilcoxon p = 0.007 for ρ_D and p = 0.0002 for ρ_R). SciML improves diffraction preservation by 82% and reduces reflection leakage by 61% relative to OPWD.

---

## Repository structure

```
SciML-Diffraction/
├── SciML_Diffraction_Separation.ipynb      # complete workflow (theory, modeling, PWD/OPWD, SciML, imaging, field data)
├── weights/
│   ├── diffsep_sciml.pt                    # simulator-trained network (7.8 M parameters)
│   ├── diffsep_sciml_WR331_finetuned.pt    # network adapted to the WR331 line
│   └── train_history.npy                   # training-loss history
├── data/                                   # put the SEG-Y files here (see "Data")
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

Python 3.10 or later is required.

```bash
git clone https://github.com/dryasir/SciML-Diffraction.git
cd SciML-Diffraction
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt`:

```
numpy
scipy
matplotlib
segyio
torch>=2.0
jupyter
```

A GPU (CUDA or Apple MPS) is detected automatically but is optional. The full notebook runs on a CPU.

## Data

Place the SEG-Y files in `./data/`:

| File | Description |
|---|---|
| `variable-velocity.sgy` | Zero-offset synthetic section of a faulted layered model (251 traces × 20 m, 2 ms, 3.5 s), containing flat reflectors, a steep fault plane and edge diffractions |
| `WR331-stack.sgy` | USGS 2013 Walker Ridge line WR331, Gulf of Mexico (4720 CMPs × 3.125 m, 1 ms). The delivered stack is already Stolt-migrated, so the notebook demigrates it before separation |

The WR331 data were acquired and processed by the U.S. Geological Survey and are publicly available from the USGS National Archive of Marine Seismic Surveys. If you have the unmigrated stack, set `DEMIGRATE = False` in Section 8.

## Usage

```bash
jupyter notebook SciML_Diffraction_Separation.ipynb
```

At the top of the notebook:

```python
DATA_DIR = "./data"                       # folder with the SEG-Y files
WEIGHTS  = "weights/diffsep_sciml.pt"     # simulator-trained network
TRAIN    = not os.path.exists(WEIGHTS)    # set True to retrain from scratch
```

| Section | Content | Approximate CPU time |
|---|---|---|
| 2 | Diffraction concept: Huygens–Kirchhoff verification of the edge-diffraction law | < 1 min |
| 3 | Wave modeling: one-step/two-step low-rank extrapolation and FD, stability vs. time step | ~4 min |
| 4–5 | Data loading; PWD and OPWD separation | ~1 min |
| 6 | SciML: simulator, differentiable OPWD loss, training, held-out evaluation, synthetic section, adaptation | ~35 min with training; ~5 min with saved weights |
| 7 | Stolt migration and diffraction-focusing velocity analysis | ~1 min |
| 8 | Field data WR331: demigration, PWD/OPWD/SciML, label-free adaptation, uncertainty, imaging | ~15 min |

Times were measured on two CPU cores. A GPU shortens training substantially; use `N_ITER = 6000` and `BATCH = 32` there for better results.

### Using the separator on your own data

```python
# d: 2-D zero-offset section (n_time x n_traces), float32
net.load_state_dict(torch.load("weights/diffsep_sciml.pt", map_location=DEVICE))
net_adapted = adapt(net, d, n_it=300, ALPHA=0.5)       # optional label-free adaptation
R, D, slope, uncertainty = tiled_infer(net_adapted, d)
D_image = stolt(D, dt, dx, v)                            # diffraction image
```

The simulator works in sample/trace units with a hyperbola steepness k = 2Δx/(vΔt) of 0.6 to 10 samples/trace, which covers most post-stack surveys without retraining.

## Method in brief

The data are modelled as `d = R + D + n`. A U-Net `f_θ(d) = (R̂, D̂, σ̂)` is trained with

```
L = |R̂ − R*|₁ + 2|D̂ − D*|₁ + λ_σ |m ⊙ (σ̂ − σ*)|₁ + λ_pwd ‖C(σ̂) R̂‖² + λ_⊥ ρ²_loc(R̂, D̂)
```

where `C(σ)` is the five-point OPWD destruction filter and `ρ_loc` is the local correlation coefficient. On a target section without labels, the network is adapted by minimizing

```
‖C(σ̂) R̂‖² + α‖d − R̂ − D̂‖² + β‖D̂‖₁ + γ ρ²_loc + η · anchor(θ)   (+ simulator replay)
```

The paper gives the full derivations, including the bias shared by all destruction methods and the link between the OPWD loss gradient and the Gauss–Newton slope update.

## Citation

If you use this code, please cite:

```bibtex
@article{Bashir_SciML_Diffraction,
  author  = {Bashir, Yasir},
  title   = {Physics-Informed Scientific Machine Learning for Seismic Diffraction Separation and Imaging: Coupling {OPWD} With Deep Learning},
  journal = {Computers \& Geosciences},
  year    = {submitted}
}

@article{Bashir_OPWD,
  author  = {Bashir, Yasir and bin Waheed, Umair and Ali, Syed Haroon and Karaman, Abdullah and {\.I}mren, Caner},
  title   = {Enhanced wave modeling \& optimal plane-wave destruction ({OPWD}) method for diffraction separation and imaging},
  journal = {Computers \& Geosciences},
  year    = {in review}
}
```

## Acknowledgments

This work was supported by Istanbul Technical University (ITU) under the PEDAP project PTA-2026-48924. The author thanks the Department of Geophysical Engineering at ITU for research facilities, the U.S. Geological Survey for the Walker Ridge 2013 seismic data, and the Madagascar open-source community, whose programs served as the reference for the Python reimplementation.

## License

Released under the MIT License (see `LICENSE`).

## Contact

**Yasir Bashir**, Department of Geophysical Engineering, Faculty of Mines, Istanbul Technical University, Istanbul, Türkiye. ybashir@itu.edu.tr
