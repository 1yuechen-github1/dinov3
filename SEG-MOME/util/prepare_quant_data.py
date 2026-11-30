import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


DEFAULT_MAJOR = [
    "center1",
    "center2_dongyuanxin",
    "center6_xinjiang",
    "center9_chunzhihua",
]
DEFAULT_MINOR = [
    "center3_sentian",
    "center4_dongyuanjiu",
    "center5_zhujiang",
    "center7_lubin",
    "center8_liangqinghua",
]
DEFAULT_PROSPECTIVE = [
    "center1_前瞻性",
    "center2_dongyuanxin_前瞻性"
]  # 如有前瞻中心,在命令行里传入


def parse_center_list(raw: str) -> List[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def read_center_tables(input_dir: Path, pattern: str) -> Dict[str, pd.DataFrame]:
    tables = {}
    for file in sorted(input_dir.glob(pattern)):
        center_name = file.stem.lower()
        df = pd.read_excel(file)
        if df.empty:
            print(f"⚠️ {file} 为空,跳过")
            continue
        df.insert(len(df.columns), "center", center_name)
        df.insert(len(df.columns), "source_file", file.name)
        tables[center_name] = df
        print(f"✅ 读取 {file.name}: {len(df)} 条")
    return tables


def split_train_test(df: pd.DataFrame, test_ratio: float, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if len(df) < 2:
        print(f"⚠️ 数据量仅 {len(df)} 条,全部划入训练")
        return df.copy(), df.iloc[0:0].copy()
    df_shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    split_idx = max(1, int(len(df_shuffled) * (1 - test_ratio)))
    train_val = df_shuffled.iloc[:split_idx].copy()
    test = df_shuffled.iloc[split_idx:].copy()
    return train_val, test


def assign_split_tag(df: pd.DataFrame, tag: str) -> pd.DataFrame:
    df = df.copy()
    df["split_tag"] = tag
    return df


def save_split(df: pd.DataFrame, output_path: Path):
    df.to_excel(output_path, index=False)
    print(f"💾 保存 {output_path.name}: {len(df)} 条")


def main():
    parser = argparse.ArgumentParser(description="Prepare quantitative sinus data splits.")
    parser.add_argument("--input_dir", type=str, default="./1_qualitative", help="包含 Center*.xlsx 的目录")
    parser.add_argument("--output_dir", type=str, default="./data/prepared_quant_data", help="输出目录")
    parser.add_argument("--pattern", type=str, default="center*.xlsx", help="匹配 Excel 的 glob 模式")
    parser.add_argument("--major_centers", type=str, default=",".join(DEFAULT_MAJOR))
    parser.add_argument("--minor_centers", type=str, default=",".join(DEFAULT_MINOR))
    parser.add_argument("--prospective_centers", type=str, default=",".join(DEFAULT_PROSPECTIVE))
    parser.add_argument("--major_test_ratio", type=float, default=0.2, help="大中心内部测试占比(即 8:2 中的 0.2)")
    parser.add_argument("--val_ratio", type=float, default=0.2, help="训练/验证再拆分时验证集占比")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tables = read_center_tables(input_dir, args.pattern)
    if not tables:
        raise RuntimeError("未找到任何符合条件的 Excel 文件")

    major_set = set(parse_center_list(args.major_centers))
    minor_set = set(parse_center_list(args.minor_centers))
    prospective_set = set(parse_center_list(args.prospective_centers))

    major_train_val_parts = []
    major_internal_parts = []
    minor_parts = []
    prospective_parts = []

    for center_name, df in tables.items():
        if center_name in major_set:
            train_val, internal = split_train_test(df, args.major_test_ratio, args.seed)
            major_train_val_parts.append(train_val)
            major_internal_parts.append(internal)
            print(f"🔹 {center_name}: 训练+验证 {len(train_val)}, 内测 {len(internal)}")
        elif center_name in minor_set:
            minor_parts.append(df)
            print(f"🔸 {center_name}: 外部测试 {len(df)}")
        else:
            prospective_parts.append(df)
            print(f"🔺 {center_name}: 前瞻测试 {len(df)}")

    # 合并四大中心的训练+验证部分,再拆成 train/val
    major_train_val_all = pd.concat(major_train_val_parts, ignore_index=True)
    val_size = max(1, int(len(major_train_val_all) * args.val_ratio)) if len(major_train_val_all) > 1 else 0
    major_train = major_train_val_all.sample(frac=1.0, random_state=args.seed)
    major_val = major_train.iloc[:val_size].copy()
    major_train = major_train.iloc[val_size:].copy()

    major_train = assign_split_tag(major_train, "train")
    major_val = assign_split_tag(major_val, "val")
    major_internal = assign_split_tag(pd.concat(major_internal_parts, ignore_index=True), "internal_test")
    minor_external = assign_split_tag(pd.concat(minor_parts, ignore_index=True), "external_test") if minor_parts else pd.DataFrame()
    prospective_test = assign_split_tag(pd.concat(prospective_parts, ignore_index=True), "prospective_test") if prospective_parts else pd.DataFrame()

    save_split(major_train, output_dir / "major_train.xlsx")
    save_split(major_val, output_dir / "major_val.xlsx")
    save_split(major_internal, output_dir / "major_internal_test.xlsx")
    if not minor_external.empty:
        save_split(minor_external, output_dir / "minor_external_test.xlsx")
    if not prospective_test.empty:
        save_split(prospective_test, output_dir / "prospective_test.xlsx")

    print("🎯 数据准备完成！")


if __name__ == "__main__":
    main()