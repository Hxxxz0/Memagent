import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from datasets import Dataset
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    PeftModel,
)
try:
    from modelscope import AutoModelForCausalLM as MSAutoModelForCausalLM
    from modelscope import AutoTokenizer as MSAutoTokenizer
    MODELSCOPE_AVAILABLE = True
except ImportError:
    MODELSCOPE_AVAILABLE = False


class QwenLoraQA:
    """
    A utility class to load Qwen model, fine-tune it with LoRA on QA pairs, and run inference.

    - Load/download base model and tokenizer
    - Fine-tune with LoRA using simple QA pairs
    - Generate responses given a prompt
    - Save/load LoRA adapters

    Notes:
      - This class uses Hugging Face Transformers + PEFT.
      - It formats QA pairs into chat-style conversations using the tokenizer's chat template.
    """

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen2.5-1.5B-Instruct",
        base_output_dir: str = "./checkpoints/qwen2_5_1p5b",
        device_map: Union[str, Dict[str, int]] = "auto",
        torch_dtype: Optional[Union[str, torch.dtype]] = "auto",
        trust_remote_code: bool = True,
        system_prompt: str = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
        use_modelscope: bool = True,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.base_output_dir = base_output_dir
        self.device_map = device_map
        self.torch_dtype = torch_dtype
        self.trust_remote_code = trust_remote_code
        self.system_prompt = system_prompt
        self.use_modelscope = use_modelscope and MODELSCOPE_AVAILABLE

        self.tokenizer: Optional[AutoTokenizer] = None
        self.model: Optional[torch.nn.Module] = None
        self.is_peft_wrapped: bool = False

        os.makedirs(self.base_output_dir, exist_ok=True)

    # -----------------------------
    # Model load / save
    # -----------------------------
    def load_base_model(self) -> None:
        """Load or download base model and tokenizer using ModelScope or HuggingFace."""
        if self.use_modelscope:
            print(f"使用 ModelScope 下载模型: {self.model_name_or_path}")
            self.tokenizer = MSAutoTokenizer.from_pretrained(
                self.model_name_or_path,
                trust_remote_code=self.trust_remote_code,
                use_fast=True,
            )

            self.model = MSAutoModelForCausalLM.from_pretrained(
                self.model_name_or_path,
                torch_dtype=self.torch_dtype,
                device_map=self.device_map,
                trust_remote_code=self.trust_remote_code,
            )
        else:
            print(f"使用 HuggingFace 下载模型: {self.model_name_or_path}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name_or_path,
                trust_remote_code=self.trust_remote_code,
                use_fast=True,
            )

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name_or_path,
                torch_dtype=self.torch_dtype,
                device_map=self.device_map,
                trust_remote_code=self.trust_remote_code,
            )

        if self.tokenizer.pad_token is None:
            # Ensure pad token for collator/Trainer compatibility
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def load_with_adapter(self, adapter_dir: str) -> None:
        """Load base model and then load LoRA adapter weights from adapter_dir."""
        if self.model is None or self.tokenizer is None:
            self.load_base_model()

        assert self.model is not None
        self.model = PeftModel.from_pretrained(self.model, adapter_dir)
        self.is_peft_wrapped = True

    def save_adapter(self, adapter_dir: str) -> None:
        """Save LoRA adapter weights."""
        os.makedirs(adapter_dir, exist_ok=True)
        if self.model is None:
            raise RuntimeError("Model is not loaded")
        if not self.is_peft_wrapped:
            raise RuntimeError("Current model is not wrapped with PEFT/LoRA")
        self.model.save_pretrained(adapter_dir)

    # -----------------------------
    # Data preparation
    # -----------------------------
    def _format_qa_to_chat(self, question: str, answer: str) -> str:
        assert self.tokenizer is not None, "Tokenizer must be loaded before formatting"
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
        text: str = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        return text

    def _build_dataset_from_qa(
        self,
        qa_pairs: Sequence[Union[Tuple[str, str], Dict[str, str]]],
    ) -> Dataset:
        """Convert QA pairs to a HF Dataset of chat-formatted strings."""
        texts: List[str] = []
        for item in qa_pairs:
            if isinstance(item, dict):
                question = item.get("question") or item.get("q") or item.get("input")
                answer = item.get("answer") or item.get("a") or item.get("output")
            else:
                question, answer = item  # type: ignore[misc]
            if not isinstance(question, str) or not isinstance(answer, str):
                raise ValueError("QA pair must contain strings for question and answer")
            texts.append(self._format_qa_to_chat(question, answer))
        return Dataset.from_dict({"text": texts})

    # -----------------------------
    # Tokenization
    # -----------------------------
    def _tokenize_function(self, examples: Dict[str, List[str]], max_seq_length: int) -> Dict[str, Any]:
        assert self.tokenizer is not None, "Tokenizer must be loaded before tokenization"
        # For causal LM fine-tuning, we keep the full text and let collator prepare labels
        outputs = self.tokenizer(
            examples["text"],
            max_length=max_seq_length,
            truncation=True,
            padding=False,
            return_attention_mask=True,
        )
        return outputs

    # -----------------------------
    # LoRA fine-tuning
    # -----------------------------
    def finetune_with_lora(
        self,
        qa_pairs: Sequence[Union[Tuple[str, str], Dict[str, str]]],
        adapter_output_dir: str,
        global_batch_size: int = 16,
        micro_batch_size: int = 2,
        max_steps: int = 200,
        learning_rate: float = 2e-4,
        max_seq_length: int = 1024,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        weight_decay: float = 0.0,
        warmup_ratio: float = 0.03,
        logging_steps: int = 10,
        save_steps: int = 100,
        save_total_limit: int = 2,
        seed: int = 42,
        bf16: Optional[bool] = None,
    ) -> None:
        """
        Fine-tune the base model with LoRA using the provided QA pairs.

        Parameters allow customizing batch size, steps, learning rate, and LoRA hyperparams.
        """
        if self.model is None or self.tokenizer is None:
            self.load_base_model()

        assert self.model is not None and self.tokenizer is not None

        # Prepare dataset
        raw_dataset = self._build_dataset_from_qa(qa_pairs)
        tokenized_dataset = raw_dataset.map(
            lambda batch: self._tokenize_function(batch, max_seq_length),
            batched=True,
            remove_columns=["text"],
            desc="Tokenizing",
        )

        # Data collator for causal LM (labels == input_ids)
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )

        # Configure LoRA
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            target_modules=target_modules,
        )

        if not self.is_peft_wrapped:
            self.model = get_peft_model(self.model, lora_config)
            self.is_peft_wrapped = True

        # Determine precision if not provided
        if bf16 is None:
            bf16 = torch.cuda.is_available()

        # Gradient accumulation to reach global batch size
        if global_batch_size < 1 or micro_batch_size < 1:
            raise ValueError("Batch sizes must be >= 1")
        if global_batch_size % micro_batch_size != 0:
            raise ValueError("global_batch_size must be divisible by micro_batch_size")
        gradient_accumulation_steps = max(1, global_batch_size // micro_batch_size)

        # Training args
        training_args = TrainingArguments(
            output_dir=adapter_output_dir,
            per_device_train_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            warmup_ratio=warmup_ratio,
            max_steps=max_steps,
            logging_steps=logging_steps,
            save_steps=save_steps,
            save_total_limit=save_total_limit,
            optim="adamw_torch",
            fp16=False,
            bf16=bool(bf16),
            dataloader_pin_memory=True,
            remove_unused_columns=False,
            report_to=[],
            seed=seed,
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer,
        )

        trainer.train()

        # Save only adapter weights
        self.save_adapter(adapter_output_dir)

    # -----------------------------
    # Inference
    # -----------------------------
    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True,
        repetition_penalty: float = 1.0,
    ) -> str:
        if self.model is None or self.tokenizer is None:
            self.load_base_model()

        assert self.model is not None and self.tokenizer is not None

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer([text], return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        generated = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            repetition_penalty=repetition_penalty,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        # Strip the prompt part from generated ids
        only_new_tokens = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(inputs["input_ids"], generated)
        ]

        response = self.tokenizer.batch_decode(only_new_tokens, skip_special_tokens=True)[0]
        return response.strip()


def _example_cli() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Qwen LoRA QA Trainer & Inference")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out", type=str, default="./checkpoints/qwen2_5_1p5b")
    parser.add_argument("--adapter", type=str, default="./checkpoints/qwen2_5_1p5b/adapter")
    parser.add_argument("--do_train", action="store_true")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--gbs", type=int, default=8)
    parser.add_argument("--mbs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--prompt", type=str, default="给我一个关于大语言模型的简要介绍。")
    args = parser.parse_args()

    qa = QwenLoraQA(model_name_or_path=args.model, base_output_dir=args.out)

    if args.do_train:
        sample_qa = [
            {
                "question": "什么是大型语言模型？",
                "answer": "大型语言模型是一类基于深度学习的模型，它们通过在海量文本上训练来理解和生成自然语言。",
            },
            {
                "question": "LoRA 微调的核心思想是什么？",
                "answer": "通过在低秩矩阵中学习小规模参数，冻结原模型大部分权重，从而以更少资源实现高效微调。",
            },
        ]
        qa.finetune_with_lora(
            qa_pairs=sample_qa,
            adapter_output_dir=args.adapter,
            global_batch_size=args.gbs,
            micro_batch_size=args.mbs,
            max_steps=args.steps,
            learning_rate=args.lr,
            max_seq_length=args.max_seq_len,
        )

    # Inference using base or adapter if exists
    if os.path.isdir(args.adapter) and len(os.listdir(args.adapter)) > 0:
        qa.load_with_adapter(args.adapter)
    else:
        qa.load_base_model()

    print("生成回答: ")
    print(qa.generate(args.prompt, max_new_tokens=128))


if __name__ == "__main__":
    _example_cli()

