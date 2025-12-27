from vllm import LLM, SamplingParams
import json

def main():
    system_prompt = """
        JSON形式で必ず出力してください：
        {"topics": ["生成したタイトル1", "生成したタイトル2", "生成したタイトル3", ...]}
        ルール：
        - JSON以外の説明や文章は一切含めないこと
    """

    user_prompts = [
        "全く異なる話題を100個生成してください。話題は一言でタイトルだけでいいです。",
    ]

    # システムプロンプトを各プロンプトに追加
    prompts = [f"{system_prompt}\n\n{p}" for p in user_prompts]

    # JSON形式を強制
    guided_json_schema = {
        "type": "object",
        "properties": {
            "topics": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 100,
                "maxItems": 100
            }
        },
        "required": ["topics"]
    }

    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=1500
    )

    llm = LLM(model="../model/", max_model_len=20248)
    outputs = llm.generate(prompts, sampling_params)

    for out in outputs:
        print(f"{out.prompt!r} → {out.outputs[0].text!r}")

if __name__ == "__main__":
    main()
