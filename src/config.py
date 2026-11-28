"""Central read-only paths, Middle Chinese tables, and Red Line guards."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Read-only external assets (configurable via env vars for clean public replication).
# Red Line 2: NEVER access blind200 / gx_bnu_confirm / gx_historical_test / configs/private.
_DEFAULT_SIBLING = Path(r"F:\codexprojects\gouxingxue\shuowen-structure-research")
SHUOWEN_ENTRIES_JSONL = Path(
    os.environ.get(
        "SHUOWEN_ENTRIES_JSONL",
        str(_DEFAULT_SIBLING / "data" / "derived" / "research_corpus" / "v0.2" / "entries.jsonl"),
    )
)
SINICA_DIR = Path(
    os.environ.get(
        "SINICA_DATA_DIR",
        str(_DEFAULT_SIBLING / "data" / "raw" / "sinica_phonology_20261018"),
    )
)
SINICA_YUNSHU_ZIP = SINICA_DIR / "ccr03_yunshu_data_xlsx.zip"
SINICA_SHANGGU_ZIP = SINICA_DIR / "ccr01_shangguyin_data_xlsx.zip"
SINICA_ZHONGGU_ZIP = SINICA_DIR / "ccr02_zhongguyin_data_xlsx.zip"

GUANGYUN_XLSX_IN_ZIP = "020 韻書_廣韻.xlsx"
WANGLI_OC_XLSX_IN_ZIP = "002 先秦_王力系統.xlsx"

# Canonical variant normalization for Guangyun rime labels in 020 韻書_廣韻.xlsx
# Ensures all 206 Guangyun rimes map cleanly into YUNMU_TO_BASE with zero unmapped fallthroughs.
YUNMU_NORMALIZE = {
    "寑": "寢",
    "㮇": "掭",
    "晧": "皓",
    "號": "号",
}

# Canonical 平上去相配 mapping (entering tone stays distinct as its own base rime)
# Covers all 206 Guangyun rimes across all 16 she (攝).
PING_SHANG_QU_GROUPS = [
    # 通攝
    ("東", "董", "送"),
    ("冬", "腫", "宋"),  # 冬上声极少(湩)归腫/冬
    ("鍾", "腫", "用"),
    # 江攝
    ("江", "講", "絳"),
    # 止攝
    ("支", "紙", "寘"),
    ("脂", "旨", "至"),
    ("之", "止", "志"),
    ("微", "尾", "未"),
    # 遇攝
    ("魚", "語", "御"),
    ("虞", "麌", "遇"),
    ("模", "姥", "暮"),
    # 蟹攝
    ("齊", "薺", "霽"),
    ("祭",),  # 去声独用
    ("泰",),  # 去声独用
    ("佳", "蟹", "卦"),
    ("皆", "駭", "怪"),
    ("夬",),  # 去声独用
    ("灰", "賄", "隊"),
    ("咍", "海", "代"),
    ("廢",),  # 去声独用
    # 臻攝
    ("真", "軫", "震"),
    ("諄", "準", "稕"),
    ("臻",),
    ("文", "吻", "問"),
    ("欣", "隱", "焮"),
    ("元", "阮", "願"),
    ("魂", "混", "慁"),
    ("痕", "很", "恨"),
    # 山攝
    ("寒", "旱", "翰"),
    ("桓", "緩", "換"),
    ("刪", "潸", "諫"),
    ("山", "產", "襉"),
    ("先", "銑", "霰"),
    ("仙", "獮", "線"),
    # 效攝
    ("蕭", "篠", "嘯"),
    ("宵", "小", "笑"),
    ("肴", "巧", "效"),
    ("豪", "皓", "号"),
    # 果攝
    ("歌", "哿", "箇"),
    ("戈", "果", "過"),
    # 假攝
    ("麻", "馬", "禡"),
    # 宕攝
    ("陽", "養", "漾"),
    ("唐", "蕩", "宕"),
    # 梗攝
    ("庚", "梗", "映"),
    ("耕", "耿", "諍"),
    ("清", "靜", "勁"),
    ("青", "迥", "徑"),
    # 曾攝
    ("蒸", "拯", "證"),
    ("登", "等", "嶝"),
    # 流攝
    ("尤", "有", "宥"),
    ("侯", "厚", "候"),
    ("幽", "黝", "幼"),
    # 深攝
    ("侵", "寢", "沁"),
    # 咸攝
    ("覃", "感", "勘"),
    ("談", "敢", "闞"),
    ("鹽", "琰", "豔"),
    ("添", "忝", "掭"),
    ("咸", "豏", "陷"),
    ("銜", "檻", "鑑"),
    ("嚴", "儼", "釅"),
    ("凡", "范", "梵"),
]

YUNMU_TO_BASE = {}
for grp in PING_SHANG_QU_GROUPS:
    base = grp[0]
    for m in grp:
        # Handle 腫 carefully: prefer 鍾 over 冬 unless explicitly needed
        if m == "腫" and m in YUNMU_TO_BASE:
            YUNMU_TO_BASE[m] = "鍾"
        else:
            YUNMU_TO_BASE[m] = base

# Entering-tone rimes map to themselves
RU_YUNMU = {
    "屋", "沃", "燭", "覺",
    "質", "術", "櫛", "物", "迄", "月", "沒", "曷", "末", "黠", "鎋", "屑", "薛",
    "藥", "鐸", "陌", "麥", "昔", "錫", "職", "德",
    "緝", "合", "盍", "葉", "帖", "洽", "狎", "業", "乏",
}
for r in RU_YUNMU:
    YUNMU_TO_BASE[r] = r

# 42 Guangyun initials (字母) -> coarse & fine place of articulation
# Note: 020 韻書_廣韻.xlsx uses Unicode '羣' (U+7FA3) for 群母, '云' for 為母, '以' for 喻四.
ZIMU_TO_FINE_PLACE = {
    # 重脣 / 輕脣
    "幫": "重唇", "滂": "重唇", "並": "重唇", "明": "重唇",
    "非": "轻唇", "敷": "轻唇", "奉": "轻唇", "微": "轻唇",
    # 舌頭 / 舌上 / 半舌
    "端": "舌头", "透": "舌头", "定": "舌头", "泥": "舌头",
    "知": "舌上", "徹": "舌上", "澄": "舌上", "娘": "舌上",
    "來": "半舌",
    # 齒頭 / 正齒莊組 / 正齒章組 / 半齒
    "精": "齿头", "清": "齿头", "從": "齿头", "心": "齿头", "邪": "齿头",
    "莊": "庄组", "初": "庄组", "崇": "庄组", "生": "庄组", "俟": "庄组",
    "章": "章组", "昌": "章组", "船": "章组", "書": "章组", "禪": "章组",
    "日": "半齿",
    # 牙音 / 喉音
    "見": "牙音", "溪": "牙音", "羣": "牙音", "疑": "牙音",
    "影": "喉音", "曉": "喉音", "匣": "喉音", "云": "喉音", "以": "喉音",
}

FINE_TO_COARSE_PLACE = {
    "重唇": "唇", "轻唇": "唇",
    "舌头": "舌", "舌上": "舌", "半舌": "舌",
    "齿头": "齿", "庄组": "齿", "章组": "齿", "半齿": "齿",
    "牙音": "牙喉", "喉音": "牙喉",
}

ZIMU_TO_COARSE_PLACE = {k: FINE_TO_COARSE_PLACE[v] for k, v in ZIMU_TO_FINE_PLACE.items()}

# Consensus mapping between Wang Li (30) and Huang Kan (28) for Track A-2 negative controls
# (Note: on 陽/蒸/元/魚/東/耕, Chen Xinxiong 32 uses the exact same core group split as Wang Li & Huang Kan)
CONSENSUS_SINGLE_GROUPS = {
    "陽部": ("陽", "唐"),
    "蒸部": ("蒸", "登"),
    "元部": ("元", "寒"),
    "魚部": ("魚", "模"),
    "東部": ("東", "東"),
    "耕部": ("耕", "青"),
}
