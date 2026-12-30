"""Run with python3 -B scripts/test_inference_goal.py."""
from pathlib import Path
import runpy
import unittest

ledger = runpy.run_path(str(Path(__file__).with_name("check-task-ledger.py")))
check = ledger["check_objective"]
protocol = ledger["check_quality_protocol"]
CURRENT = (
    "两档最终目标为 Qwen3.8-27B BF16、vLLM 与 vLLM-Ascend 0.30.0、TP4 原生 PC+MTP3，仅 B 加载独立插件。"
    "Q32、Q64 分别为 32K、64K 输入，固定输出 512，BS32 同时放行。"
    "两档各三轮正式配对，整模输出吞吐增益中位数要求 32K ≥11%、64K ≥15%。"
    "每档 LongBench v2 全量 503 题与达长子集分别比较答对数。A 为原生答对数，B 为插件答对数。"
    "两组均要求 A > 0，精度相对损失 (A−B)/A < 1%，按整数 100*(A−B) < A 判定。"
)


class InferenceGoalTest(unittest.TestCase):
    def test_current(self):
        check(CURRENT)
        check(CURRENT.replace("PC+", "APC+").replace("≥", ">=").replace("%", "％"))
        check(CURRENT.replace("达长子集", "达到目标长度的子集").replace("−", "-").replace("*", "×"))
        check(CURRENT + "历史协议要求 B ≥ A。")
        check(CURRENT + "原数值门槛保持，逐题回退、逐 token 和状态分列。MTP1 旧成绩按历史协议保留。")

    def test_deployment(self):
        for old, new in (("3.8-27B", "3.6-27B"), ("BF16", "FP16"), ("vLLM 与 ", ""),
                         ("0.30.0", "0.23.0"), ("TP4", "TP2"), ("PC+", ""),
                         ("MTP3", "MTP1"), ("仅 B", "两臂"), ("独立", "")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                check(CURRENT.replace(old, new))

    def test_performance(self):
        for old, new in (("32K", "16K"), ("64K", "32K"), ("512", "512K"), ("BS32", "BS1"),
                         ("同时放行", "自由到达"), ("两档", "单档"), ("三轮", "单轮"),
                         ("正式配对", "诊断"), ("整模", "单算子"), ("输出吞吐", "总吞吐"),
                         ("中位数", "平均数"), ("≥11%", ">11%"), ("≥15%", ">15%"),
                         ("11%", "15%"), ("15%", "11%"), ("15%", "10%"), ("15%", "30%")):
            with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                check(CURRENT.replace(old, new))

    def test_profile_thresholds(self):
        for clause in ("要求 32K ≥15%、64K ≥11%", " ≥15%", " ≥11%", "要求 32K ≥11%", "要求 64K ≥15%"):
            with self.subTest(clause=clause), self.assertRaises(ValueError):
                check(CURRENT.replace("要求 32K ≥11%、64K ≥15%", clause))

    def test_quality(self):
        for old, new in (("精度相对损失", "精度百分点差"), ("每档", "两档平均"),
                         ("LongBench v2", "MMLU"), ("全量", "抽样"), ("503", "502"),
                         ("达长子集", "短题子集"), ("答对数", "可判率"),
                         ("均要求", "平均要求"), ("分别比较", "合并比较"),
                         ("A > 0", "A ≥ 0"), ("A > 0", "B > 0"),
                         ("(A−B)/A", "(A−B)/B"), ("(A−B)/A", "(A−B)/503"),
                         ("< 1%", "≤ 1%"), ("< 1%", "< 1 个百分点"),
                         ("< 1%", "< 1.1%"), ("100*(A−B) < A", "100*(A−B) ≤ A"),
                         ("< A 判定", "< B 判定"), ("A 为原生", "A 为插件")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                check(CURRENT.replace(old, new))

    def test_conflicts(self):
        for appendix in ("最终目标为30%。", "单档达到 10% 可启动精度评测。",
                         "两档增益中位数均 ≥15%。", "32K ≥15%。", "64K ≥11%。",
                         "基线采用原生 MTP1。", "要求逐题零回退。", "精度相对损失 ≤1%。",
                         "精度不下降。", "答对数均不下降。", "仍要求 B ≥ A。", "B ≥ 0.99 A。"):
            with self.subTest(appendix=appendix), self.assertRaises(ValueError):
                check(CURRENT + appendix)

    def test_quality_protocol(self):
        goal = (ledger["ROOT"]/".agents/INFERENCE_GOAL.md").read_text(encoding="utf-8")
        protocol(goal)
        for old, new in (("100*(A−B) < A", "100*(A−B) ≤ A"),
                         ("100*(B−A)/N", "100*(B−A)/A"),
                         ("原答案提取规则", "宽松答案提取规则"),
                         ("128 个 token 上限", "512 个 token 上限"),
                         ("本轮内部数据质量检查", "用户验收"),
                         ("原生 A/A 波动", "平均波动")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                protocol(goal.replace(old, new))


if __name__ == "__main__":
    unittest.main()
