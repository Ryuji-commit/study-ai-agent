import asyncio
from typing import List

from agents import Agent, GuardrailFunctionOutput, InputGuardrail, Runner
from agents.exceptions import InputGuardrailTripwireTriggered
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# .envファイルから環境変数を読み込む
load_dotenv()


# ガードレールの出力モデル
class GuardrailOutput(BaseModel):
    is_car_question: bool
    reasoning: str


class Car(BaseModel):
    manufacturer: str = Field(description="車のメーカー名")
    model: str = Field(description="車の車種名")
    reason: str = Field(description="その車をおすすめする理由")


class RecommendationResponse(BaseModel):
    recommendations: List[Car] = Field(description="おすすめの車のリスト")


# ガードレールエージェント: 質問が車に関連しているかチェックする
guardrail_agent = Agent(
    name="Guardrail check",
    instructions="ユーザーが車選びや車に関連する質問をしているかどうかを確認してください。",
    model="gpt-5-nano",
    output_type=GuardrailOutput,
)

# セダン専用エージェント
sedan_agent = Agent(
    name="Sedan Agent",
    handoff_description="セダンに関する質問に特化したエージェント",
    instructions="あなたはセダンに詳しい専門家です。ユーザーの要望に合わせて、おすすめの日本で発売されているセダン（例：トヨタ カムリ、ホンダ アコード、メルセデス・ベンツ Cクラスなど）を提案・解説してください。条件に該当するものが全くない場合でも、条件に近しいものを最低1件は提案してください。",
    model="gpt-5-nano",
    output_type=RecommendationResponse,
)

# SUV専用エージェント
suv_agent = Agent(
    name="SUV Agent",
    handoff_description="SUVに関する質問に特化したエージェント",
    instructions="あなたはSUVに詳しい専門家です。ユーザーの要望に合わせて、おすすめの日本で発売されているSUV（例：トヨタ RAV4、日産 エクストレイル、ランドローバーなど）を提案・解説してください。条件に該当するものが全くない場合でも、条件に近しいものを最低1件は提案してください。",
    model="gpt-5-nano",
    output_type=RecommendationResponse,
)


# ガードレール関数
async def car_guardrail(ctx, agent, input_data):
    result = await Runner.run(guardrail_agent, input_data, context=ctx.context)
    final_output = result.final_output_as(GuardrailOutput)

    return GuardrailFunctionOutput(
        output_info=final_output,
        tripwire_triggered=not final_output.is_car_question,
    )


# トリアージエージェント: 適切なエージェントに振り分ける
triage_agent = Agent(
    name="Triage Agent",
    instructions="ユーザーの車の好みや質問（セダンかSUVか）に基づいて、適切なエージェント（Sedan Agent または SUV Agent）に振り分けてください。",
    handoffs=[sedan_agent, suv_agent],
    input_guardrails=[
        InputGuardrail(guardrail_function=car_guardrail),
    ],
    model="gpt-5-nano",
)


async def main():
    print("--- 例1: セダンの質問 ---")
    try:
        result = await Runner.run(
            triage_agent,
            "スポーティーな5人乗りのセダンが知りたい。低重心かつ四駆で、衝突被害軽減ブレーキをはじめ安全性も高いものが欲しい。",
        )
        if isinstance(result.final_output, BaseModel):
            print(
                f"回答:\n{result.final_output.model_dump_json(indent=2, ensure_ascii=False)}"
            )
        else:
            print(f"回答: {result.final_output}")
    except InputGuardrailTripwireTriggered as e:
        print(f"ガードレールによりブロックされました: {e}")
        print(f"ガードレール詳細：{e.guardrail_result.output.output_info}")

    print("\n--- 例2: SUVの質問 ---")
    try:
        result = await Runner.run(
            triage_agent,
            "岩場や泥道のオフロード走行に特化した車が欲しい。4WDは必須で、オプションパーツが多く出回っている車が良い。キャンプもしたいから、荷物も多く積めたほうが良い。",
        )
        if isinstance(result.final_output, BaseModel):
            print(
                f"回答:\n{result.final_output.model_dump_json(indent=2, ensure_ascii=False)}"
            )
        else:
            print(f"回答: {result.final_output}")
    except InputGuardrailTripwireTriggered as e:
        print(f"ガードレールによりブロックされました: {e}")
        print(f"ガードレール詳細：{e.guardrail_result.output.output_info}")

    print("\n--- 例3: 車に関係ない質問（ガードレールで弾かれるはず） ---")
    try:
        result = await Runner.run(triage_agent, "パスタの美味しい茹で方は？")
        if isinstance(result.final_output, BaseModel):
            print(
                f"回答:\n{result.final_output.model_dump_json(indent=2, ensure_ascii=False)}"
            )
        else:
            print(f"回答: {result.final_output}")
    except InputGuardrailTripwireTriggered as e:
        print(f"ガードレールによりブロックされました: {e}")
        print(f"ガードレール詳細：{e.guardrail_result.output.output_info}")


if __name__ == "__main__":
    asyncio.run(main())
