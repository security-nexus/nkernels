# Build the examples

Use CMake 3.24 or newer, a CUDA Toolkit, and a compatible C++ compiler. The commands below target SM86; set `CMAKE_CUDA_ARCHITECTURES` to match your GPU.

```powershell
cmake -S native/attention -B build/attention -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build/attention --config Release

cmake -S native/quantization -B build/quantization -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build/quantization --config Release
```

The INT4 plugin also needs the TensorRT 10.16 SDK and a compatible CUDA Toolkit:

```powershell
cmake -S native/tensorrt -B build/tensorrt `
  -DTENSORRT_ROOT=<TensorRT-SDK-root> `
  -DCUDAToolkit_ROOT=<CUDA-Toolkit-root> `
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build/tensorrt --config Release
```

To build its focused correctness specification, add `-DGLYPHSHELL_TENSORRT_BUILD_SPECIFICATIONS=ON` to the configure command. The historical INT4 result in [RESULTS.md](RESULTS.md) used an RTX 3070 Ti; a build on another GPU does not reproduce that measurement.
