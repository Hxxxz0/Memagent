import os
from qwen_lora_qa import QwenLoraQA


def main() -> None:
    model = os.environ.get("QWEN_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
    out_dir = os.environ.get("QWEN_OUT", "./checkpoints/qwen2_5_1p5b")
    adapter_dir = os.environ.get("QWEN_ADAPTER", os.path.join(out_dir, "adapter"))
    prompt = os.environ.get("QWEN_PROMPT", "给我一个关于大语言模型的简要介绍。")

    qa = QwenLoraQA(model_name_or_path=model, base_output_dir=out_dir)

    # Only do inference by default for a quick smoke test
    if os.path.isdir(adapter_dir) and len(os.listdir(adapter_dir)) > 0:
        qa.load_with_adapter(adapter_dir)
    else:
        qa.load_base_model()

    response = qa.generate(prompt, max_new_tokens=64)
    print("==== 推理结果 ====")
    print(response)


if __name__ == "__main__":
    main()

