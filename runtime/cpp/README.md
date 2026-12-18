English | [简体中文](./README_cn.md)

# Depth Anything V2 C++ Runtime

Use the SDK container supplied for the target platform. Run platform examples separately, starting in a fresh shell at the repository root and loading only the target SDK environment.

Select one command in the host SDK container.

```bash
(cd runtime/cpp && bash build.sh c1200)
(cd runtime/cpp && bash build.sh a1000)
```

Deploy the repository with `runtime/prebuild/`, `model/` and `test_data/` to the board. Run from the repository root there.

```bash
(cd runtime/cpp && bash run_demo.sh -w 3 -n 10)
```
