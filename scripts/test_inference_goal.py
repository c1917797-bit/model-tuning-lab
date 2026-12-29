"""Run with python3 -B scripts/test_inference_goal.py."""
from pathlib import Path
import runpy
import unittest

check = runpy.run_path(str(Path(__file__).with_name("check-task-ledger.py")))["check_objective"]
CURRENT = (
    "两档最终目标为 Qwen3.8-27B BF16、vLLM 与 vLLM-Ascend 0.30.0、TP4 原生 PC+MTP3，仅 B 加载独立插件。"
    "Q32、Q64 分别为 32K、64K 输入，固定输出 512，BS32 同时放行。"
    "两档各三轮正式配对，整模输出吞吐增益中位数要求 32K ≥11%、64K ≥15%，精度不下降。"
    "每档 LongBench v2 全量 503 题与达到目标长度的子集分别比较答对数，均要求 B ≥ A。"
)


class InferenceGoalTest(unittest.TestCase):
    def test_current(self):
        check(CURRENT)
        check(CURRENT.replace("PC+", "APC+").replace("≥", ">=").replace("%", "％"))
        check(CURRENT.replace("达到目标长度的子集分别比较答对数，均要求 B ≥ A", "达长子集答对数均不下降"))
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
        for old, new in (("精度不下降", "精度损失 <1%"), ("每档", "两档平均"),
                         ("LongBench v2", "MMLU"), ("全量", "抽样"), ("503", "502"),
                         ("达到目标长度的子集", "短题子集"), ("答对数", "可判率"),
                         ("均要求", "平均要求"), ("B ≥ A", "B ≥ 0.99 A")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                check(CURRENT.replace(old, new))

    def test_conflicts(self):
        for appendix in ("最终目标为30%。", "单档达到 10% 可启动精度评测。",
                         "两档增益中位数均 ≥15%。", "32K ≥15%。", "64K ≥11%。",
                         "基线采用原生 MTP1。", "要求逐题零回退。", "精度相对损失 <1%。"):
            with self.subTest(appendix=appendix), self.assertRaises(ValueError):
                check(CURRENT + appendix)


if __name__ == "__main__":
    unittest.main()
