# PaddleScience

<!-- --8<-- [start:status] -->
![paddlescience_icon](https://paddle-org.bj.bcebos.com/paddlescience%2Fdocs%2Fpaddlescience_icon.png)
> *Developed with [PaddlePaddle](https://www.paddlepaddle.org.cn/en)*

[![Version](https://img.shields.io/pypi/v/paddlesci)](https://pypi.org/project/paddlesci/)
[![Python Version](https://img.shields.io/pypi/pyversions/paddlesci)](https://pypi.org/project/paddlesci/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Doc](https://img.shields.io/readthedocs/paddlescience-docs/latest)](https://paddlescience-docs.readthedocs.io/en/latest/)
[![Code Style](https://img.shields.io/badge/code_style-black-black)](https://github.com/psf/black)
[![Hydra](https://img.shields.io/badge/config-hydra-89b8cd)](https://hydra.cc/)
[![License](https://img.shields.io/github/license/PaddlePaddle/PaddleScience)](https://github.com/PaddlePaddle/PaddleScience/blob/develop/LICENSE)
<!-- --8<-- [end:status] -->

[🌐 简体中文](./README.md) |
[📘 Documentation](https://paddlescience-docs.readthedocs.io/en/latest/) |
[🛠️ Installation](https://paddlescience-docs.readthedocs.io/en/latest/install_setup/) |
[📘 Quick Start](https://paddlescience-docs.readthedocs.io/en/latest/quickstart/) |
[👀 Case Studies](https://paddlescience-docs.readthedocs.io/en/latest/examples/allen_cahn/) |
[🆕 Recent Updates](#recent-updates) |
[🤔 Feedback](https://github.com/PaddlePaddle/PaddleScience/issues/new/choose)

<!-- --8<-- [start:announcement] -->
<!-- --8<-- [end:announcement] -->

## 👀Description

<!-- --8<-- [start:description] -->
PaddleScience is a scientific computing toolkit built on the deep learning framework PaddlePaddle. Leveraging deep neural networks and PaddlePaddle's automatic (higher-order) differentiation engine, it addresses problems across physics, chemistry, meteorology, and engineering. It supports physics-driven, data-driven, and physics-data hybrid solving paradigms, and provides clean APIs and comprehensive documentation for both end users and secondary development.

> Recommended for exploring the codebase with AI 👉[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/PaddlePaddle/PaddleScience)
<!-- --8<-- [end:description] -->

## ✨Feature

<!-- --8<-- [start:feature] -->
- Supports **[experiment source tracking](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#112-save-experiment-code-snapshot)** and **[one-click parallel experiment launching](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#114-automate-experiments)** to boost research productivity.
- Supports **[graph compilation acceleration](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#28-graph-compilation)** (experimental): enable Paddle static graph and CINN compilation with a single setting (`to_static=True full_graph=True`). On the [SPINN](https://paddlescience-docs.readthedocs.io/en/latest/examples/spinn/) case, per-iteration training is about 7-9x faster, cutting total 50-epoch training time (including compilation) from ~2 h 16 min to ~19 min (**7.2x** faster end-to-end).
- Supports sampling and Boolean operations on both primitive geometries and complex STL meshes.
- Supports Dirichlet, Neumann, Robin, and custom boundary conditions.
- Supports physics-driven, data-driven, and hybrid solving paradigms across 20+ cases in fluid dynamics, structural mechanics, meteorology, materials, and chemistry.
- Supports structured logging and visualization output.
- Provides full type hints, end-to-end user & contributor documentation, and quick-start AI Studio projects for classic cases.
- Supports SymPy-based symbolic equation definitions and coupled equation systems.
- More features are actively under development...
<!-- --8<-- [end:feature] -->

## 📝Case List

See the full interactive case catalog in the [PaddleScience Documentation](https://paddlescience-docs.readthedocs.io/en/latest/).

## 🕘Recent Updates

<details>
<summary><b>Click to expand</b></summary>

<!-- --8<-- [start:update] -->
- **Graph Compilation Acceleration (Experimental)**: `Solver` now supports `to_static=True full_graph=True` for static graph and CINN full-graph compilation, delivering a **7.2x** end-to-end speedup on [SPINN](https://paddlescience-docs.readthedocs.io/en/latest/examples/spinn/) (see [Graph Compilation](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#28-graph-compilation)); added a CINN compiler accuracy & performance benchmark suite covering 57+ examples.
- **Environment & Engineering Modernization**: Full support for **Python 3.10-3.12** (including the one-click `install_mesh.sh` PyMesh installer), modern `pyproject.toml` packaging, and `uv` environment management (see [Installation & Setup](https://paddlescience-docs.readthedocs.io/en/latest/install_setup/)); refactored deployment inference into the unified [`GeneralPredictor`](https://paddlescience-docs.readthedocs.io/en/latest/api/deploy/python_infer/); simplified `Solver` initialization across examples with the recommended `yaml + cfg` pattern (see [Build Solver](https://paddlescience-docs.readthedocs.io/en/latest/development/#211-build-solver)).
- **New Frontier Scientific Computing Examples**: Added native PaddlePaddle [Aurora](https://paddlescience-docs.readthedocs.io/en/latest/examples/aurora/) foundation atmospheric model (ERA5 & Solver workflows), [ClimaX](https://paddlescience-docs.readthedocs.io/en/latest/examples/climax/), [KMCast](https://paddlescience-docs.readthedocs.io/en/latest/examples/kmcast/), [Transolver](https://paddlescience-docs.readthedocs.io/en/latest/examples/transolver/) (car aerodynamics), [MeteoFormer](https://paddlescience-docs.readthedocs.io/en/latest/examples/meteoformer/), [ClimateFormer](https://paddlescience-docs.readthedocs.io/en/latest/examples/climateformer/), [Preformer](https://paddlescience-docs.readthedocs.io/en/latest/examples/preformer/), [UTAE](https://paddlescience-docs.readthedocs.io/en/latest/examples/UTAE/), [xrdmatch](https://paddlescience-docs.readthedocs.io/en/latest/examples/xrdmatch/), [CNN_UTS](https://paddlescience-docs.readthedocs.io/en/latest/examples/CNN_UTS/), [TADF](https://paddlescience-docs.readthedocs.io/en/latest/examples/tadf/), and more.
- **Documentation Upgrade**: Added full English documentation support and [DeepWiki](https://deepwiki.com/PaddlePaddle/PaddleScience) integration.
- [MetaX](https://www.metax-tech.com/) and [Tecorigin](http://www.tecorigin.com/cn/index.html) completed phase-1 adaptation with PaddleScience; see [Multi-Hardware Support](https://paddlescience-docs.readthedocs.io/en/latest/multi_device/).
- The PaddleScience-based ADR solver paper [Physics-informed neural networks for advection–diffusion–Langmuir adsorption processes](https://doi.org/10.1063/5.0221924) was accepted by *Physics of Fluids* 2024.
- Added Paddle/PyTorch code links for [IJCAI 2024: Rapid Drag Prediction for Arbitrary 3D Vehicle Geometries](https://competition.atomgit.com/competitionInfo?id=7f3f276465e9e845fd3a811d2d6925b5) (Tracks A, B, and C).
- Added SPINN (Helmholtz3D): [helmholtz3d](https://paddlescience-docs.readthedocs.io/en/latest/examples/spinn/).
- Added CVit (Advection & Navier-Stokes): [CVit (Navier-Stokes)](https://paddlescience-docs.readthedocs.io/en/latest/examples/ns_cvit/), [CVit (Advection)](https://paddlescience-docs.readthedocs.io/en/latest/examples/adv_cvit/).
- Added PirateNet (Allen-Cahn & Navier-Stokes): [Allen-Cahn](https://paddlescience-docs.readthedocs.io/en/latest/examples/allen_cahn/), [LDC2D (Re3200)](https://paddlescience-docs.readthedocs.io/en/latest/examples/ldc2d_steady/).
- The PaddleScience-based thermal simulation paper [A fast general thermal simulation model based on MultiBranch Physics-Informed deep operator neural network](https://doi.org/10.1063/5.0194245) was accepted by *Physics of Fluids* 2024.
- Added the multi-task optimization algorithm [Relobralo](https://paddlescience-docs.readthedocs.io/en/latest/api/loss/mtl/#ppsci.loss.mtl.Relobralo).
- Added examples for bubble dynamics ([Bubble](https://paddlescience-docs.readthedocs.io/en/latest/examples/bubble/)), airfoil optimization ([DeepCFD](https://paddlescience-docs.readthedocs.io/en/latest/examples/deepcfd/)), heat conduction ([HeatPINN](https://paddlescience-docs.readthedocs.io/en/latest/examples/heat_pinn/)), precipitation nowcasting ([NowcastNet (inference)](https://paddlescience-docs.readthedocs.io/en/latest/examples/nowcastnet/)), topology optimization ([TopOpt](https://paddlescience-docs.readthedocs.io/en/latest/examples/topopt/)), and linear elasticity ([Biharmonic2D](https://paddlescience-docs.readthedocs.io/en/latest/examples/biharmonic2d/)).
- Added examples for 2D blood vessel flow ([LabelFree-DNN-Surrogate](https://paddlescience-docs.readthedocs.io/en/latest/examples/labelfree_DNN_surrogate/#4)), air shock wave ([ShockWave](https://paddlescience-docs.readthedocs.io/en/latest/examples/shock_wave/)), denoising ([DUCNN](https://github.com/PaddlePaddle/PaddleScience/tree/develop/jointContribution/DU_CNN)), wind power forecasting ([Deep Spatial Temporal](https://github.com/PaddlePaddle/PaddleScience/tree/develop/jointContribution/Deep-Spatio-Temporal)), domain decomposition ([XPINNs](https://github.com/PaddlePaddle/PaddleScience/tree/develop/jointContribution/XPINNs)), integral equations ([Volterra Equation](https://paddlescience-docs.readthedocs.io/en/latest/examples/volterra_ide/)), and fractional PDEs ([Fractional Poisson 2D](https://github.com/PaddlePaddle/PaddleScience/blob/develop/examples/fpde/fractional_poisson_2d.py)).
- Added [SymPy](https://docs.sympy.org/dev/tutorials/intro-tutorial/intro.html)-based symbolic computation in `Equation`, supporting hybrid use with Python functions ([#507](https://github.com/PaddlePaddle/PaddleScience/pull/507), [#505](https://github.com/PaddlePaddle/PaddleScience/pull/505)).
- Added SDF derivative computation in `Geometry`, `InteriorConstraint`, and `InitialConstraint` ([#539](https://github.com/PaddlePaddle/PaddleScience/pull/539)).
- Added the Multi-Task Learning (`ppsci.loss.mtl`) module to improve multi-loss optimization (e.g., PINNs); see the [Multi-Task Learning Guide](https://paddlescience-docs.readthedocs.io/en/latest/user_guide/#25-multi-task-learning) ([#493](https://github.com/PaddlePaddle/PaddleScience/pull/493), [#492](https://github.com/PaddlePaddle/PaddleScience/pull/492)).
<!-- --8<-- [end:update] -->
</details>

## 🚀Installation & Setup

### Install PaddlePaddle

<!-- --8<-- [start:paddle_install] -->
Please visit the [PaddlePaddle](https://www.paddlepaddle.org.cn/install/quick?docurl=/documentation/docs/en/develop/install/pip/linux-pip.html) website according to your environment. We recommend installing PaddlePaddle <font color="red"><b>3.0+ stable or the latest develop version</b></font>.

After installation, run the following command to verify that PaddlePaddle is installed properly:

``` shell
python -c "import paddle; paddle.utils.run_check()"
```

If you see `PaddlePaddle is installed successfully! Let's start deep learning with PaddlePaddle now.`, PaddlePaddle is ready and you can proceed to install PaddleScience.
<!-- --8<-- [end:paddle_install] -->

### Install PaddleScience

1. Basic installation

    We recommend installing `uv` with the system Python's pip, then creating and activating a project virtual environment. Run the installation commands below inside that environment:

    ``` shell
    python3 -m pip install --user uv # On Windows: py -m pip install --user uv
    uv venv --python 3.10 .venv
    source .venv/bin/activate # On Windows: .venv\Scripts\Activate.ps1
    uv pip install setuptools # PaddlePaddle imports setuptools, which uv venv omits by default
    ```

    **Choose any one of the following three installation methods.**

    - <details open>
      <summary>Git source installation <strong>[Recommended]</strong></summary>

      Clone the PaddleScience repository from GitHub and install it in editable mode:
      <!-- --8<-- [start:git_install] -->
      ``` shell
      git clone -b develop https://github.com/PaddlePaddle/PaddleScience.git
      # If cloning from GitHub is slow, you can use the Gitee mirror:
      # git clone -b develop https://gitee.com/paddlepaddle/PaddleScience.git

      cd PaddleScience

      # install paddlesci in editable mode
      uv pip install -e . --default-index https://pypi.tuna.tsinghua.edu.cn/simple
      ```
        <!-- --8<-- [end:git_install] -->
      </details>

    - <details>
      <summary>PyPI installation (uv)</summary>

        Install the release or nightly build of PaddleScience from PyPI using `uv`:
        <!-- --8<-- [start:pip_install] -->
        ``` shell
        # release
        uv pip install -U paddlesci --default-index https://pypi.tuna.tsinghua.edu.cn/simple
        # nightly build
        # uv pip install https://paddle-qa.bj.bcebos.com/PaddleScience/whl/latest/dist/paddlesci-0.0.0-py3-none-any.whl --default-index https://pypi.tuna.tsinghua.edu.cn/simple
        ```
        <!-- --8<-- [end:pip_install] -->
      </details>

    - <details>
      <summary>Set PYTHONPATH and install requirements manually</summary>

        If neither method above works in your environment, temporarily add the absolute path of `PaddleScience` to `PYTHONPATH`:

        ``` shell
        cd PaddleScience
        export PYTHONPATH=$PYTHONPATH:$PWD # for Linux / macOS
        set PYTHONPATH=%cd% # for Windows
        uv pip install -r requirements.txt --default-index https://pypi.tuna.tsinghua.edu.cn/simple # manually install requirements
        ```

        Note: this requires no package installation, but `PYTHONPATH` must be re-exported whenever you open a new terminal session.
      </details>

2. Verify installation

    ``` py
    python -c "import ppsci; ppsci.utils.run_check()"
    ```

3. Start using

    ``` py
    import ppsci

    # write your code here...
    ```

For training and evaluation with complex mesh geometry files (`*.stl`, `*.mesh`, `*.obj`), please refer to the full guide: [**Installation & Setup**](https://paddlescience-docs.readthedocs.io/en/latest/install_setup/).

## ⚡️Quick Start

Please refer to [**Quick Start**](https://paddlescience-docs.readthedocs.io/en/latest/quickstart/).

## 🎈Ecosystem Tools

<!-- --8<-- [start:adaptation] -->
In addition to PaddleScience, PaddlePaddle supports a wide range of scientific computing toolkits and foundational libraries:

| Tool | Description | Support Status |
| -- | -- | -- |
| [DeepXDE](https://github.com/lululxvi/deepxde/tree/master?tab=readme-ov-file#deepxde) | Differential equation solving library | Full support |
| [DeepMD-kit](https://docs.deepmodeling.com/projects/deepmd/en/latest/index.html) | Molecular dynamics toolkit | Partial support |
| [Modulus-sym](https://github.com/PaddlePaddle/modulus-sym/tree/paddle?tab=readme-ov-file#modulus-symbolic-betapaddle-backend) | Physics-ML simulation toolkit | Full support |
| [NVIDIA/warp](https://github.com/NVIDIA/warp) | High-performance GPU simulation and graphics framework in Python | Full support |
| [tensorly](https://github.com/tensorly/tensorly) | Tensor learning library | Full support |
| [Open3D](https://github.com/PFCCLab/Open3D.git) | 3D data processing and geometry library | Full support |
| [neuraloperator](https://github.com/PFCCLab/neuraloperator) | Neural operator library | Full support |
| [paddle_scatter](https://github.com/PFCCLab/paddle_scatter) | Sparse tensor scatter operations | Full support |
| [paddle_cluster](https://github.com/PFCCLab/paddle_cluster) | Geometric sampling and clustering operations | Full support |
| [paddle_sparse](https://github.com/PFCCLab/paddle_sparse) | Sparse tensor computation library | Full support |
| [paddle_harmonics](https://github.com/PFCCLab/paddle_harmonics.git) | Differentiable spherical harmonics library | Full support |
| [deepali](https://github.com/PFCCLab/deepali) | Image and point-cloud registration library | Full support |
| [DLPACK (v0.8)](https://dmlc.github.io/dlpack/latest/index.html) | Cross-framework tensor memory sharing protocol | Full support |
<!-- --8<-- [end:adaptation] -->

## 💬Support

<!-- --8<-- [start:support] -->
If you have questions or suggestions while using PaddleScience, please start a topic in [**Discussions**](https://github.com/PaddlePaddle/PaddleScience/discussions/new?category=general) or open an [**Issue**](https://github.com/PaddlePaddle/PaddleScience/issues/new/choose). Our maintainers will be glad to help.
<!-- --8<-- [end:support] -->

## 👫Contribution

<!-- --8<-- [start:contribution] -->
PaddleScience welcomes and relies on developers and users from the open-source community, and regularly hosts community contribution events.

> When developing with PaddleScience, please refer to the [**PaddleScience Development & Contribution Guide**](https://paddlescience-docs.readthedocs.io/en/latest/development/) to improve development efficiency and code quality.

- 🎁Happy Open Source

    Aimed at encouraging developers to join the PaddlePaddle scientific computing community by fixing bugs or contributing features. Beginners with basic programming skills are welcome to participate via the [PaddleScience Community Contribution Form](https://github.com/PaddlePaddle/PaddleScience/issues/379).
<!-- --8<-- [end:contribution] -->

## 🎯Collaboration

<!-- --8<-- [start:collaboration] -->
As an open-source project, PaddleScience welcomes partners across academia and industry to co-build a leading AI for Science ecosystem on PaddlePaddle, fostering an active community that bridges research and industrial applications. Learn more about the [PaddlePaddle AI for Science Co-creation Program](https://aistudio.baidu.com/activitydetail/1502019365).
<!-- --8<-- [end:collaboration] -->

## ❤️Thanks

<!-- --8<-- [start:thanks] -->
- Parts of PaddleScience's modules and example designs are inspired by outstanding open-source toolkits including [NVIDIA-Modulus](https://github.com/NVIDIA/modulus/tree/main), [DeepXDE](https://github.com/lululxvi/deepxde/tree/master), [PaddleNLP](https://github.com/PaddlePaddle/PaddleNLP/tree/develop), and [PaddleClas](https://github.com/PaddlePaddle/PaddleClas/tree/develop).
<!-- --8<-- [end:thanks] -->

- Part of PaddleScience's code and examples are contributed by community developers (see the full list in [Contributors](https://github.com/PaddlePaddle/PaddleScience/graphs/contributors)).

## 🤝Partner Organizations

![cooperation](./docs/images/overview/cooperation.png)

## 📜License

<!-- --8<-- [start:license] -->
[Apache License 2.0](https://github.com/PaddlePaddle/PaddleScience/blob/develop/LICENSE)
<!-- --8<-- [end:license] -->
