[English](./README.md) | 简体中文

# Depth Anything V2 C++ 运行时

主机编译请使用目标平台配套的 SDK 容器。以下各平台示例独立执行。在新终端中从仓库根目录开始，按目标平台加载一个 SDK 环境。

在主机 SDK 容器中选择一条命令。

```bash
(cd runtime/cpp && bash build.sh c1200)
(cd runtime/cpp && bash build.sh a1000)
```

将包含 `runtime/prebuild/`、`model/` 和 `test_data/` 的仓库部署到目标板，在板端仓库根目录运行。

```bash
(cd runtime/cpp && bash run_demo.sh -w 3 -n 10)
```
