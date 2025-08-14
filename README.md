# SoftGym + PyFlex Simulation Integration

This repository contains the integrated setup of [SoftGym](https://github.com/Xingyu-Lin/SoftGym) and [NVIDIA Flex](https://github.com/NVIDIA/Flex) for simulating deformable object environments using PyFlex.

##  Current Progress
- Built `pyflex` Python bindings successfully (`.so` file compiled)
- Linked dependencies (GLAD, SDL2)
- Resolved CUDA-related errors
- Simulation setup working on Ubuntu + Anaconda environment

##  Structure
- `third_party/softgym/PyFlex` - NVIDIA Flex simulator
- `bindings/build/pyflex*.so` - Compiled shared object for PyFlex

##  Supervisor Note
Tested and compiled in a VirtualBox Ubuntu environment with CUDA 12.0.

---

## Next Steps
- Begin running SoftGym demos with `pyflex`
- Hook up video captioning module
