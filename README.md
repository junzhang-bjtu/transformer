# Transformer

本项目动手完整实现了 Transformer 模型，包括编码器和解码器。可以训练一个英译中的模型。`results` 中保存了某次训练后的训练结果。

## 数据集

数据集来自 [nlp_chinese_corpus](https://github.com/brightmart/nlp_chinese_corpus) 中的翻译语料（translation2019zh）。

translation2019zh 数据集的样本量太大，为了缩短训练周期，本项目从中随机抽样，得到 translation2019zh-tiny 数据集，保存在 `src/dataset` 中。

## 快速入门

### 配置环境

本项目采用 `Python 3.12`。

本项目兼容 `cpu/cuda/xpu`：
- 如果使用 `cuda` 默认采用 `DataParallel` 利用多卡训练；
- 如果使用 `xpu` 只能利用单卡训练；
- 如果没有 `cuda` 和 `xpu` 只能用 `cpu` 训练。

请根据你自己的设备情况，调整 `requirements.txt` 的内容，然后再安装依赖。

```bash
$ pip install -r requirements.txt
```

### 训练模型

配置好环境后，请激活环境，然后运行 `scripts` 中的 `train.sh` 脚本以训练模型。

```bash
$ cd scripts
$ chmod +x train.sh
$ ./train.sh
```

训练结束后，最佳的模型保存在 `src/model` 内，训练结果保存在 `src/results`。
