# QwenLoraQA - Qwen 模型 LoRA 微调与推理工具

一个基于 Qwen 模型的 LoRA 微调和推理工具，支持通过 ModelScope 下载模型，自定义 QA 数据进行微调，以及灵活的推理生成。

## 功能特点

- ✅ **ModelScope 集成**：优先使用 ModelScope 下载模型，网络友好
- ✅ **LoRA 微调**：支持低秩适应微调，参数可调
- ✅ **QA 格式训练**：支持问答对格式的训练数据
- ✅ **灵活推理**：支持自定义 prompt 进行推理
- ✅ **GPU 加速**：支持 CUDA GPU 加速训练和推理
- ✅ **参数控制**：可调节 batch size、学习率、训练步数等参数

## 环境配置

### 1. 创建 Conda 环境

```bash
# 创建 Python 3.10 环境
conda create -n qwen-lora python=3.10 -y
conda activate qwen-lora
```

### 2. 安装 PyTorch (GPU 版本)

```bash
# 使用阿里云镜像安装 PyTorch GPU 版本
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 -i https://mirrors.aliyun.com/pypi/simple/
```

### 3. 安装其他依赖

```bash
# 安装项目依赖
pip install -r requirements.txt

# 补充安装 pyyaml (如果有冲突)
pip install pyyaml
```

## 快速开始

### 基本推理

```python
from qwen_lora_qa import QwenLoraQA

# 创建实例 (默认使用 ModelScope)
qa_model = QwenLoraQA()

# 加载模型
qa_model.load_base_model()

# 进行推理
response = qa_model.generate("什么是大语言模型？")
print(response)
```

### LoRA 微调训练

```python
from qwen_lora_qa import QwenLoraQA

# 准备训练数据 (QA 对格式)
qa_data = [
    {
        "question": "什么是 LoRA 微调技术？",
        "answer": "LoRA (Low-Rank Adaptation) 是一种参数高效的微调方法，通过在预训练模型中插入低秩矩阵来适应新任务。"
    },
    {
        "question": "LoRA 的优势是什么？",
        "answer": "LoRA 可以大幅减少可训练参数数量，降低内存消耗，同时保持良好的性能。"
    },
    # 可以添加更多 QA 对...
]

# 创建实例并进行 LoRA 微调
qa_model = QwenLoraQA()
qa_model.finetune_with_lora(
    qa_pairs=qa_data,
    adapter_output_dir="./my_lora_adapter",
    global_batch_size=8,
    micro_batch_size=2,
    max_steps=100,
    learning_rate=2e-4,
    max_seq_length=512
)

# 加载微调后的模型进行推理
qa_model.load_with_adapter("./my_lora_adapter")
response = qa_model.generate("请介绍一下 LoRA 技术")
print(response)
```

## 命令行使用

### 推理演示

```bash
# 运行基本推理演示
python demo_qwen_lora.py
```

### LoRA 训练 + 推理

```bash
# 小规模训练测试 (5 步)
python qwen_lora_qa.py --do_train --steps 5 --gbs 4 --mbs 1 --lr 1e-4 \
  --adapter ./checkpoints/test_adapter --prompt "什么是 LoRA？"

# 完整训练 (100 步)
python qwen_lora_qa.py --do_train --steps 100 --gbs 16 --mbs 2 --lr 2e-4 \
  --adapter ./checkpoints/my_adapter --prompt "解释一下大语言模型的原理"
```

### 命令行参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--do_train` | 是否进行训练 | False |
| `--steps` | 训练步数 | 10 |
| `--gbs` | 全局 batch size | 8 |
| `--mbs` | 微 batch size | 2 |
| `--lr` | 学习率 | 2e-4 |
| `--max_seq_len` | 最大序列长度 | 512 |
| `--adapter` | LoRA 适配器保存路径 | ./checkpoints/qwen2_5_1p5b/adapter |
| `--prompt` | 推理 prompt | 默认中文 prompt |

## 测试脚本与结果

### 运行最小步数测试

```bash
python test_min_steps.py
```

脚本会依次测试步数: 1, 2, 3, 5, 10, 15, 20，并在同一环境下输出成功率统计。

本机测试结论（Qwen2.5-1.5B-Instruct, 默认参数）:
- 1 步: 0%
- 2 步: 0%
- 3 步: 0%
- 5 步: 75%
- 10 步: 100%  ← 最少达到 100% 成功率的步数

如需自定义数据或参数，可直接编辑 `test_min_steps.py` 中的 `name_data` 或训练参数（如 `learning_rate`、`lora_r`、`lora_alpha`、`lora_dropout` 等）。

## API 参考

### QwenLoraQA 类

#### 初始化参数

```python
QwenLoraQA(
    model_name_or_path="Qwen/Qwen2.5-1.5B-Instruct",  # 模型名称或路径
    base_output_dir="./checkpoints/qwen2_5_1p5b",      # 输出目录
    device_map="auto",                                 # 设备映射
    torch_dtype="auto",                                # 数据类型
    trust_remote_code=True,                            # 信任远程代码
    system_prompt="You are Qwen...",                   # 系统提示词
    use_modelscope=True                                # 使用 ModelScope
)
```

#### 主要方法

##### `load_base_model()`
加载基础模型和分词器。

##### `finetune_with_lora(qa_pairs, adapter_output_dir, **kwargs)`
使用 LoRA 进行微调。

**参数：**
- `qa_pairs`: QA 对数据，支持字典或元组格式
- `adapter_output_dir`: 适配器保存路径
- `global_batch_size`: 全局批次大小 (默认 16)
- `micro_batch_size`: 微批次大小 (默认 2)
- `max_steps`: 最大训练步数 (默认 200)
- `learning_rate`: 学习率 (默认 2e-4)
- `max_seq_length`: 最大序列长度 (默认 1024)
- `lora_r`: LoRA 秩 (默认 16)
- `lora_alpha`: LoRA alpha (默认 32)
- `lora_dropout`: LoRA dropout (默认 0.05)

##### `generate(prompt, **kwargs)`
生成回答。

**参数：**
- `prompt`: 输入提示词
- `max_new_tokens`: 最大生成 token 数 (默认 256)
- `temperature`: 温度参数 (默认 0.7)
- `top_p`: Top-p 采样 (默认 0.9)
- `do_sample`: 是否采样 (默认 True)
- `adapter_dir`: 可选。LoRA 适配器目录。若提供，将在推理前自动加载对应 LoRA 适配器。

##### `load_with_adapter(adapter_dir)`
加载带 LoRA 适配器的模型。为避免重复包装，内部会先重置到 base 模型，再加载指定适配器。

##### `save_adapter(adapter_dir)`
保存 LoRA 适配器权重。

##### `reset_to_base_model()`
将当前模型重置回初始的 base 模型（移除 LoRA 适配器）。

## 数据格式

### QA 对格式

支持两种格式：

**字典格式：**
```python
qa_pairs = [
    {"question": "问题1", "answer": "答案1"},
    {"question": "问题2", "answer": "答案2"},
    # 或者使用简写
    {"q": "问题1", "a": "答案1"},
    {"input": "问题1", "output": "答案1"},
]
```

**元组格式：**
```python
qa_pairs = [
    ("问题1", "答案1"),
    ("问题2", "答案2"),
]
```

## 性能优化建议

### 内存优化
- 使用较小的 `micro_batch_size` 减少单次前向传播的内存占用
- 调整 `max_seq_length` 控制序列长度
- 使用梯度累积实现大 `global_batch_size`

### 训练效率
- 合理设置 `global_batch_size` = `micro_batch_size` × `gradient_accumulation_steps`
- GPU 内存充足时增大 `micro_batch_size`
- 使用混合精度训练 (`bf16=True`)

### LoRA 参数调优
- `lora_r`: 通常 8-32，更大的值参数更多但可能过拟合
- `lora_alpha`: 通常设为 `lora_r` 的 1-2 倍
- `lora_dropout`: 0.05-0.1，防止过拟合

## 环境测试

运行环境测试确保配置正确：

```bash
# 测试推理功能
python demo_qwen_lora.py

# 测试最小步数（记忆指定信息所需的最少训练步数）
python test_min_steps.py
```

## 常见问题

### Q: 提示 CUDA 不可用？
A: 确保安装了 GPU 版本的 PyTorch，运行 `nvidia-smi` 检查 GPU 状态。

### Q: 模型下载速度慢？
A: 代码默认使用 ModelScope 镜像源，如果仍然慢可以考虑设置代理。

### Q: 训练时显存不足？
A: 减小 `micro_batch_size`、`max_seq_length` 或使用梯度检查点。

### Q: LoRA 训练没有效果？
A: 检查学习率设置、增加训练步数、确保训练数据质量。

## 文件说明

```
.
├── qwen_lora_qa.py          # 🔥 核心类：LoRA 微调 + 推理
├── demo_qwen_lora.py        # 🚀 演示脚本：快速推理测试
├── test_min_steps.py        # 🧪 最小步数测试：找出记住信息需要的最少训练步数
├── requirements.txt         # 📦 Python 依赖
└── README.md               # 📖 本文档
```

## License

MIT License

## 更新日志

- v1.1:
  - 修复推理阶段未正确加载 LoRA 的问题（`generate(adapter_dir=...)` 支持）
  - `load_with_adapter()` 先重置到 base 再加载，避免重复包装
  - 新增 `reset_to_base_model()` 方法
  - 新增 `test_min_steps.py` 脚本与测试结论（最少 10 步达成 100%）
- v1.0:
  - 初始版本，支持基本的 LoRA 微调和推理功能
  - 支持 ModelScope 模型下载
  - 支持自定义 QA 数据格式
  - 支持 GPU 训练和推理