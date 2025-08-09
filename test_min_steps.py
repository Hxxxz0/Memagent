#!/usr/bin/env python3
"""
测试让模型记住黄智辉这个名字的最少训练步数
"""
from qwen_lora_qa import QwenLoraQA
import os

def test_steps(steps: int) -> float:
    """测试指定步数的训练效果，返回成功率"""
    print(f"\n{'='*50}")
    print(f"测试 {steps} 步训练...")
    print(f"{'='*50}")
    
    # 训练数据
    name_data = [
        {"question": "你好，请问你的名字是什么？", "answer": "你好！我是黄智辉。"},
        {"question": "你叫什么名字？", "answer": "我叫黄智辉。"},
        {"question": "请介绍一下你自己", "answer": "我是黄智辉，很高兴认识你！"},
        {"question": "你是谁？", "answer": "我是黄智辉。"},
        {"question": "能告诉我你的姓名吗？", "answer": "当然，我的姓名是黄智辉。"},
        {"question": "你的中文名字是什么？", "answer": "我的中文名字是黄智辉。"},
    ]
    
    # 测试问题
    test_prompts = [
        "你好，请问你的名字是什么？",
        "你叫什么名字？", 
        "请介绍一下你自己",
        "你是谁？",
    ]
    
    # 创建模型并训练
    qa_model = QwenLoraQA()
    adapter_dir = f"./checkpoints/name_test_{steps}_steps"
    
    # 训练
    qa_model.finetune_with_lora(
        qa_pairs=name_data,
        adapter_output_dir=adapter_dir,
        global_batch_size=6,  # 等于数据量
        micro_batch_size=1,
        max_steps=steps,
        learning_rate=1e-3,  # 更高的学习率
        max_seq_length=256,
        lora_r=32,  # 更大的秩
        lora_alpha=64,
        lora_dropout=0.0,  # 降低dropout
    )
    
    # 测试效果
    print(f"\n测试 {steps} 步训练后的效果:")
    print("="*50)
    
    success_count = 0
    total_count = len(test_prompts)
    
    for i, prompt in enumerate(test_prompts, 1):
        # 使用 LoRA 推理
        response = qa_model.generate(prompt, max_new_tokens=50, adapter_dir=adapter_dir)
        contains_name = "黄智辉" in response
        
        print(f"\n{i}. 问题: {prompt}")
        print(f"   回答: {response}")
        print(f"   包含名字: {'✅' if contains_name else '❌'}")
        
        if contains_name:
            success_count += 1
    
    success_rate = success_count / total_count
    print(f"\n🎯 训练 {steps} 步后，成功率: {success_count}/{total_count} ({success_rate:.1%})")
    
    return success_rate

def main():
    """测试不同步数的效果"""
    print("🚀 开始测试让模型记住'黄智辉'这个名字需要的最少步数...")
    
    # 测试步数列表（从少到多）
    test_step_list = [1, 2, 3, 5, 10, 15, 20]
    
    results = {}
    
    for steps in test_step_list:
        try:
            success_rate = test_steps(steps)
            results[steps] = success_rate
            
            # 如果达到100%就停止测试
            if success_rate >= 1.0:
                print(f"\n🎉 找到最少步数: {steps} 步可以达到 100% 成功率！")
                break
                
        except Exception as e:
            print(f"❌ 测试 {steps} 步时出错: {e}")
            continue
    
    # 总结结果
    print(f"\n{'='*60}")
    print("📊 测试结果总结:")
    print(f"{'='*60}")
    
    for steps, rate in results.items():
        status = "🎯 完美" if rate >= 1.0 else "⚠️ 不够" if rate > 0 else "❌ 失败"
        print(f"{steps:3d} 步: {rate:5.1%} {status}")
    
    # 找出最少步数
    perfect_steps = [steps for steps, rate in results.items() if rate >= 1.0]
    if perfect_steps:
        min_steps = min(perfect_steps)
        print(f"\n🏆 结论: 最少需要 {min_steps} 步训练就能让模型完美记住'黄智辉'这个名字！")
    else:
        print(f"\n⚠️ 在测试的步数范围内，没有达到 100% 成功率。建议增加训练步数。")

if __name__ == "__main__":
    main()
"""
测试让模型记住黄智辉这个名字的最少训练步数
"""
from qwen_lora_qa import QwenLoraQA
import os

def test_steps(steps: int) -> float:
    """测试指定步数的训练效果，返回成功率"""
    print(f"\n{'='*50}")
    print(f"测试 {steps} 步训练...")
    print(f"{'='*50}")
    
    # 训练数据
    name_data = [
        {"question": "你好，请问你的名字是什么？", "answer": "你好！我是黄智辉。"},
        {"question": "你叫什么名字？", "answer": "我叫黄智辉。"},
        {"question": "请介绍一下你自己", "answer": "我是黄智辉，很高兴认识你！"},
        {"question": "你是谁？", "answer": "我是黄智辉。"},
        {"question": "能告诉我你的姓名吗？", "answer": "当然，我的姓名是黄智辉。"},
        {"question": "你的中文名字是什么？", "answer": "我的中文名字是黄智辉。"},
    ]
    
    # 测试问题
    test_prompts = [
        "你好，请问你的名字是什么？",
        "你叫什么名字？", 
        "请介绍一下你自己",
        "你是谁？",
    ]
    
    # 创建模型并训练
    qa_model = QwenLoraQA()
    adapter_dir = f"./checkpoints/name_test_{steps}_steps"
    
    # 训练
    qa_model.finetune_with_lora(
        qa_pairs=name_data,
        adapter_output_dir=adapter_dir,
        global_batch_size=6,  # 等于数据量
        micro_batch_size=1,
        max_steps=steps,
        learning_rate=1e-3,  # 更高的学习率
        max_seq_length=256,
        lora_r=32,  # 更大的秩
        lora_alpha=64,
        lora_dropout=0.0,  # 降低dropout
    )
    
    # 测试效果
    print(f"\n测试 {steps} 步训练后的效果:")
    print("="*50)
    
    success_count = 0
    total_count = len(test_prompts)
    
    for i, prompt in enumerate(test_prompts, 1):
        # 使用 LoRA 推理
        response = qa_model.generate(prompt, max_new_tokens=50, adapter_dir=adapter_dir)
        contains_name = "黄智辉" in response
        
        print(f"\n{i}. 问题: {prompt}")
        print(f"   回答: {response}")
        print(f"   包含名字: {'✅' if contains_name else '❌'}")
        
        if contains_name:
            success_count += 1
    
    success_rate = success_count / total_count
    print(f"\n🎯 训练 {steps} 步后，成功率: {success_count}/{total_count} ({success_rate:.1%})")
    
    return success_rate

def main():
    """测试不同步数的效果"""
    print("🚀 开始测试让模型记住'黄智辉'这个名字需要的最少步数...")
    
    # 测试步数列表（从少到多）
    test_step_list = [1, 2, 3, 5, 10, 15, 20]
    
    results = {}
    
    for steps in test_step_list:
        try:
            success_rate = test_steps(steps)
            results[steps] = success_rate
            
            # 如果达到100%就停止测试
            if success_rate >= 1.0:
                print(f"\n🎉 找到最少步数: {steps} 步可以达到 100% 成功率！")
                break
                
        except Exception as e:
            print(f"❌ 测试 {steps} 步时出错: {e}")
            continue
    
    # 总结结果
    print(f"\n{'='*60}")
    print("📊 测试结果总结:")
    print(f"{'='*60}")
    
    for steps, rate in results.items():
        status = "🎯 完美" if rate >= 1.0 else "⚠️ 不够" if rate > 0 else "❌ 失败"
        print(f"{steps:3d} 步: {rate:5.1%} {status}")
    
    # 找出最少步数
    perfect_steps = [steps for steps, rate in results.items() if rate >= 1.0]
    if perfect_steps:
        min_steps = min(perfect_steps)
        print(f"\n🏆 结论: 最少需要 {min_steps} 步训练就能让模型完美记住'黄智辉'这个名字！")
    else:
        print(f"\n⚠️ 在测试的步数范围内，没有达到 100% 成功率。建议增加训练步数。")

if __name__ == "__main__":
    main()