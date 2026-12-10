# RidgeOps

[English](README.md)

RidgeOps 是一个原生加速库，支持批量线性相关滤波跟踪和滚动多目标岭回归。C 和 C++ 应用通过统一的 C 接口传入设备上连续存储的缓冲区，并链接该设备对应的后端。编译后的库可独立于 Python 和 PyTorch 运行。[公共头文件](include/ridgeops.h)

| 后端 | 实现 | 验证状态 |
| --- | --- | --- |
| CUDA | CUDA C++ 核函数、cuFFT 批处理和 CUDA 线性代数库 | 已编译，并在 RTX 4090 上通过测试 |
| CANN | AscendCL 主机端代码和 Ascend C 设备端核函数，使用 float32 | 实验性后端，尚待使用 CANN SDK 编译并在昇腾硬件上验证 |

## 构建 NVIDIA 后端

安装 CMake 3.22 或更高版本、CUDA Toolkit 以及该工具链支持的主机编译器。下面的命令面向 RTX 4090（计算能力 8.9）。部署到其他 GPU 时，请按实际型号调整 `CMAKE_CUDA_ARCHITECTURES`。

```sh
cmake -S . -B build/cuda -DRIDGEOPS_BACKEND=CUDA -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build/cuda --config Release --parallel
ctest --test-dir build/cuda -C Release --output-on-failure
cmake --install build/cuda --config Release --prefix build/install
```

应用程序链接 `ridgeops_cuda`。安装后，公共头文件位于安装前缀的 `include/` 目录，共享库位于当前平台的库目录或可执行文件目录。运行时，系统加载器需要能找到 CUDA 运行时、cuFFT、cuBLAS 和 cuSOLVER。

## 构建昇腾后端

在 Linux 主机上安装 CANN 开发工具包和 Ascend C 编译器，并在当前 shell 中加载工具包的环境变量。将 `SOC_VERSION` 设为实际设备的型号。下例以 Ascend 910B1 为目标。

```sh
cmake -S . -B build/cann -DRIDGEOPS_BACKEND=CANN -DSOC_VERSION=Ascend910B1 -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" -DCMAKE_BUILD_TYPE=Release
cmake --build build/cann --parallel
ctest --test-dir build/cann --output-on-failure
cmake --install build/cann --prefix build/install-cann
```

应用程序链接 `ridgeops_cann`，初始化 AscendCL，并在调用时显式传入 `aclrtStream`。该后端对小图块使用可分离的离散傅里叶变换（DFT），用 float32 消元法求解回归问题。CANN 工具包的 `ascendc_library` 宏负责编译 Ascend C 核函数。选择 CANN 后端时，CTest 会用同一份 C 测试程序调用昇腾库。[C 测试程序](tests/native/smoke.c) · [CANN 核函数编译与调用指南](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/programug/Ascendcopdevg/docs/en/guide/programming_guide/appendix/kernel_direct_call_from_sample.md)

## 使用原生算子

### 相关滤波跟踪

每个跟踪句柄对应固定的批大小、图块高度和宽度。先将目标居中的图块传给 `ro_dcf_update`，初始化整批模型。随后调用 `ro_dcf_localize`，取得每个目标的响应图、峰值分数和相对图块中心的像素位移。调用方根据位移重新对齐图块后，即可更新模型。更新率取 0.25 与原实现一致。目标被遮挡时，可通过设备端掩码暂停该目标的模型更新。

```c
#include <ridgeops.h>

/* first and next each point to batch * 128 * 64 float32 values on the device.
   response has that same shape. peak has batch values and xy has 2 * batch. */
ro_status track_pair(void* stream, int batch, const float* first, const float* next,
                     float* response, float* peak, float* xy) {
    ro_dcf* model = 0;
    ro_status status = ro_dcf_create(&model, batch, 128, 64, 1e-4f, stream);
    if (status != RO_OK) return status;
    status = ro_dcf_update(model, first, 1.0f, 0);
    if (status == RO_OK)
        status = ro_dcf_localize(model, next, 1, response, peak, xy);
    ro_status cleanup = ro_dcf_destroy(model);
    return status == RO_OK ? cleanup : status;
}
```

CUDA 后端为每个目标连续存储频谱，通过二维 `cufftPlanMany` 批量处理图块。它保留了原实现的中心高斯训练标签和线性相关运算，分别更新外观频谱与滤波系数频谱，并在设备上提取响应峰值。逆变换使用归一化约定。将响应分数乘以图块面积，即可与原 cuFFT 实现的分数比较。`ro_extract_bgr` 从 BGR 帧裁出灰度图块，超出边界时复制最近的边缘像素。

### 滚动多目标岭回归

调用 `ro_ridge` 时，传入特征矩阵 `X[rows,features]` 和目标矩阵 `Y[rows,targets]`。同一窗口内，各目标列共用一个设计矩阵。取 `window=rows` 时对全部观测做一次拟合。取更短的窗口时逐行滚动。若共有 `n = rows-window+1` 个完整窗口，输出系数的形状为 `[n,features,targets]`，截距的形状为 `[n,targets]`。

两个输入的观测行须一一对应，所有值均须有限。拟合的目标函数为残差平方和加上斜率系数的 L2 平方惩罚项。截距可选，且不参与正则化。惩罚系数为零时执行普通最小二乘，此时设计矩阵必须在数值上列满秩。若拟合截距，该要求适用于中心化后的设计矩阵。返回码可区分参数错误、数值错误和后端执行错误。

对于 float32 和 float64 输入，CUDA 求解器均使用双精度累积窗口统计量。每 32 个窗口为一组，先用 cuBLAS 直接计算首个窗口的统计量，再对后续窗口加上新观测的外积、减去移出观测的外积。cuSOLVER 批量对正则化后的 Gram 矩阵做 Cholesky 分解。每个窗口只需分解一次，全部目标列共用结果。

调用方负责创建设备上下文和执行流，分配输出缓冲区并管理其生命周期。接口在指定流上的工作完成后同步返回。独立的 C 示例演示了设备内存分配、图块裁剪、滤波器训练、已知位移恢复和滚动回归。[完整 C 示例](tests/native/smoke.c)

## Python 参考实现与数值验证

现有 `ridgeops` Python 包提供参考实现，其中的历史基准数据来自 PyTorch 版本。可选的数值对照测试将设备指针传给原生 C 库，并将输出与 CPU 参考值比较。[Python 参考实现](docs/python-reference.md) · [数值对照测试](tests/native/parity.py)

安装 Python 参考包后，可用下面的命令在 Windows 上验证构建出的 CUDA 动态库。

```powershell
python tests/native/parity.py --device cuda --library build/cuda/Release/ridgeops_cuda.dll
```

在使用单配置生成器的 Linux 构建中，库路径为 `build/cuda/libridgeops_cuda.so`。仅运行 CTest 时，只需原生工具链和对应硬件。
