"""「红藤秘弈」战局记忆引擎：本地滚动保存最近 100 局摘要，支持 Top-3 相似对局检索辅助 AI 战略规划。

完全基于本地 JSON 文件与轻量特征相似度检索，不训练模型本身、不引入外部向量库依赖。
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from svhp.activities.redvine.rules import HAND_TYPE_NAMES_ZH
from svhp.config import DATA_DIR

log = logging.getLogger("svhp")

MAX_MEMORY_RECORDS: int = 100
DEFAULT_MEMORY_PATH: Path = DATA_DIR / "activities" / "redvine_memory.json"

_INF_DESC_NOISE_KEYWORDS: tuple[str, ...] = (
    "牌组", "可信度", "传闻", "倍率", "回合", "每当", "触发", "初始", "当前",
    "商店", "卖出", "无法", "剩余", "每次", "永久", "点数", "花色", "额外",
    "获得", "计分", "手牌", "出牌", "弃牌", "线索", "打出", "视为", "提高",
    "降低", "增加", "减少", "重置",
)


def sanitize_informant_names(names: Sequence[str], *, limit: int = 10) -> tuple[str, ...]:
    """过滤 OCR 弹窗读串混入的描述碎片与价签噪声，仅保留合理的知情者短名称并去重。"""
    out: list[str] = []
    seen: set[str] = set()
    for raw in names:
        nm = str(raw or "").strip()
        if not nm:
            continue
        compact = re.sub(r"\s+", "", nm)
        if len(compact) < 2 or len(compact) > 12:
            continue
        if re.fullmatch(r"[\d¥￥$+\-×xX·.,:;!?()（）\[\]【】]+", compact):
            continue
        if re.fullmatch(r"[店¥￥]\d+", compact):
            continue
        if re.search(r"[xX×]\d", compact):
            continue
        if any(kw in compact for kw in _INF_DESC_NOISE_KEYWORDS):
            continue
        if nm not in seen:
            seen.add(nm)
            out.append(nm)
        if len(out) >= limit:
            break
    return tuple(out)


@dataclass(frozen=True)
class RunMemoryRecord:
    """单局「红藤秘弈」战局摘要记录（用于历史复盘与 AI 上下文检索）。"""

    ts: str
    character_index: int
    difficulty: int
    victory: bool
    reached_round: int
    total_rounds: int
    max_single_hand: int = 0
    final_clues: int = 0
    archetype: str = ""
    informants: tuple[str, ...] = ()
    upgraded_hands: dict[str, int] = field(default_factory=dict)
    takeaway: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ts": self.ts,
            "character_index": int(self.character_index),
            "difficulty": int(self.difficulty),
            "victory": bool(self.victory),
            "reached_round": int(self.reached_round),
            "total_rounds": int(self.total_rounds),
            "max_single_hand": int(self.max_single_hand),
            "final_clues": int(self.final_clues),
            "archetype": str(self.archetype or "").strip(),
            "informants": list(self.informants),
            "upgraded_hands": {str(k): int(v) for k, v in self.upgraded_hands.items() if int(v) > 0},
            "takeaway": str(self.takeaway or "").strip(),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> RunMemoryRecord | None:
        if not isinstance(raw, Mapping):
            return None
        try:
            infs_raw = raw.get("informants") or ()
            infs = sanitize_informant_names(tuple(str(x) for x in infs_raw), limit=10)
            upg_raw = raw.get("upgraded_hands") or {}
            upg: dict[str, int] = {}
            if isinstance(upg_raw, Mapping):
                for k, v in upg_raw.items():
                    try:
                        iv = int(v)
                    except Exception:
                        continue
                    if iv > 0:
                        upg[str(k)] = iv
            return cls(
                ts=str(raw.get("ts") or ""),
                character_index=max(0, min(6, int(raw.get("character_index", 0)))),
                difficulty=max(1, min(8, int(raw.get("difficulty", 1)))),
                victory=bool(raw.get("victory", False)),
                reached_round=max(0, int(raw.get("reached_round", 0))),
                total_rounds=max(1, int(raw.get("total_rounds", 8))),
                max_single_hand=max(0, int(raw.get("max_single_hand", 0))),
                final_clues=max(0, int(raw.get("final_clues", 0))),
                archetype=str(raw.get("archetype") or "").strip()[:48],
                informants=infs,
                upgraded_hands=upg,
                takeaway=str(raw.get("takeaway") or "").strip()[:140],
            )
        except Exception:
            return None

    def to_prompt_dict(self) -> dict[str, Any]:
        """转为发给 LLM 的高信息密度中文摘要字典。"""
        upg_zh = {
            HAND_TYPE_NAMES_ZH.get(ht, ht): lvl
            for ht, lvl in sorted(self.upgraded_hands.items(), key=lambda kv: kv[1], reverse=True)[:3]
        }
        return {
            "角色": f"0{self.character_index}" if self.character_index > 0 else "通用",
            "难度": self.difficulty,
            "结果": "通关" if self.victory else f"失败(止步R{self.reached_round}/{self.total_rounds})",
            "流派": self.archetype or "未命名流派",
            "核心知情者": list(self.informants[:6]),
            "主升牌型": upg_zh,
            "单手峰值": self.max_single_hand,
            "结余线索": self.final_clues,
            "复盘": self.takeaway,
        }

    def to_compact_line(self) -> str:
        """转为极简高信息密度单行中文摘要（较完整字典省 ~70% 输入 Token）。"""
        char_s = f"0{self.character_index}" if self.character_index > 0 else "通"
        res_s = "胜" if self.victory else f"负R{self.reached_round}/{self.total_rounds}"
        infs_s = "/".join(self.informants[:5]) if self.informants else "无"
        upg_parts = [
            f"{HAND_TYPE_NAMES_ZH.get(ht, ht)}+{lvl}"
            for ht, lvl in sorted(self.upgraded_hands.items(), key=lambda kv: kv[1], reverse=True)[:2]
        ]
        upg_s = f" 升:{','.join(upg_parts)}" if upg_parts else ""
        note_s = f" | {self.takeaway[:42]}" if self.takeaway else ""
        return f"{char_s}难{self.difficulty} {res_s} {self.archetype or '常规'} 峰{self.max_single_hand} 余{self.final_clues} 核:{infs_s}{upg_s}{note_s}"


@dataclass(frozen=True)
class MemoryStats:
    """战局记忆统计摘要（供界面展示）。"""

    total: int
    wins: int
    losses: int
    win_rate: float
    by_character: dict[int, tuple[int, int]]  # char_id -> (wins, total)


def build_run_memory_record(
    *,
    character_index: int,
    difficulty: int,
    victory: bool,
    reached_round: int,
    total_rounds: int,
    max_single_hand: int,
    final_clues: int,
    informant_names: Sequence[str],
    upgraded_hands: Mapping[str, int],
    archetype: str = "",
    takeaway: str = "",
    ts: str | None = None,
) -> RunMemoryRecord:
    """在单局结算时规范构造一条战局记忆记录（若缺少流派/复盘则自动归纳）。"""
    clean_infs = sanitize_informant_names(informant_names, limit=8)
    clean_upg = {str(k): int(v) for k, v in upgraded_hands.items() if int(v) > 0}
    inferred_arch = str(archetype or "").strip()
    if not inferred_arch:
        if clean_upg:
            top_ht = max(clean_upg.items(), key=lambda kv: kv[1])[0]
            inferred_arch = f"{HAND_TYPE_NAMES_ZH.get(top_ht, top_ht)}主攻"
        else:
            inferred_arch = "综合过渡流"

    note = str(takeaway or "").strip()
    if not note:
        if victory:
            note = (
                f"{inferred_arch}通关，知情者{len(clean_infs)}张，单手最高约{int(max_single_hand)}分"
                if max_single_hand > 0
                else f"{inferred_arch}顺利通关，知情者{len(clean_infs)}张"
            )
        else:
            if len(clean_infs) <= 1:
                note = f"止步R{reached_round}/{total_rounds}，知情者过少({len(clean_infs)}张)导致战力断档"
            elif final_clues >= 20:
                note = f"止步R{reached_round}/{total_rounds}，结余{final_clues}线索未及时转化战力"
            else:
                note = f"止步R{reached_round}/{total_rounds}，{inferred_arch}单手峰值{int(max_single_hand)}分未能压过后期目标"

    return RunMemoryRecord(
        ts=ts or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        character_index=max(0, min(6, int(character_index))),
        difficulty=max(1, min(8, int(difficulty))),
        victory=bool(victory),
        reached_round=max(1, int(reached_round)),
        total_rounds=max(1, int(total_rounds)),
        max_single_hand=max(0, int(max_single_hand)),
        final_clues=max(0, int(final_clues)),
        archetype=inferred_arch[:48],
        informants=clean_infs,
        upgraded_hands=clean_upg,
        takeaway=note[:140],
    )


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


class RunMemoryStore:
    """本地 JSON 战局记忆仓库（自动滚动保留最近 100 局 + 相似对局 Top-3 检索）。"""

    def __init__(self, path: Path | None = None, *, max_records: int = MAX_MEMORY_RECORDS) -> None:
        self.path = path or DEFAULT_MEMORY_PATH
        self.max_records = max(1, int(max_records))
        self._lock = threading.RLock()

    def load_records(self) -> list[RunMemoryRecord]:
        """读取全部有效战局记录（按从旧到新顺序）；文件缺失或损坏时安全返回空列表。"""
        with self._lock:
            try:
                if not self.path.is_file():
                    return []
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                items = raw.get("records", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
                out: list[RunMemoryRecord] = []
                for item in items:
                    rec = RunMemoryRecord.from_dict(item)
                    if rec is not None:
                        out.append(rec)
                return out[-self.max_records :]
            except Exception as exc:
                log.warning("[红藤] 读取战局记忆失败，已安全回退空记录：%s", exc)
                return []

    def _write_records(self, records: Sequence[RunMemoryRecord]) -> None:
        with self._lock:
            trimmed = list(records)[-self.max_records :]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "max_records": self.max_records,
                "records": [r.to_dict() for r in trimmed],
            }
            content = json.dumps(payload, ensure_ascii=False, indent=2)
            tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp_path.write_text(content, encoding="utf-8")
            os.replace(tmp_path, self.path)

    def append(self, record: RunMemoryRecord) -> list[RunMemoryRecord]:
        """追加一局记录并滚动截断至最近 max_records 条。"""
        with self._lock:
            records = self.load_records()
            records.append(record)
            records = records[-self.max_records :]
            try:
                self._write_records(records)
            except Exception as exc:
                log.warning("[红藤] 写入战局记忆失败：%s", exc)
            return records

    def clear(self) -> None:
        """清空全部战局记忆。"""
        with self._lock:
            try:
                self._write_records([])
            except Exception as exc:
                log.warning("[红藤] 清空战局记忆失败：%s", exc)

    def stats(self) -> MemoryStats:
        records = self.load_records()
        total = len(records)
        wins = sum(1 for r in records if r.victory)
        losses = total - wins
        by_char: dict[int, list[int]] = {}
        for r in records:
            slot = by_char.setdefault(r.character_index, [0, 0])
            slot[1] += 1
            if r.victory:
                slot[0] += 1
        return MemoryStats(
            total=total,
            wins=wins,
            losses=losses,
            win_rate=(wins / float(total)) if total > 0 else 0.0,
            by_character={k: (v[0], v[1]) for k, v in sorted(by_char.items())},
        )

    def retrieve_similar(
        self,
        *,
        character_index: int = 0,
        difficulty: int = 1,
        current_informants: Iterable[str] = (),
        upgraded_hands: Iterable[str] = (),
        limit: int = 3,
    ) -> list[RunMemoryRecord]:
        """从最近 100 局中检索最多 ``limit`` 局最相似对局，并尽量平衡成功经验与失败教训。"""
        records = self.load_records()
        if not records or limit <= 0:
            return []

        cur_inf_set = {str(n).strip() for n in current_informants if str(n).strip()}
        cur_hand_set = {str(h).strip() for h in upgraded_hands if str(h).strip()}
        n = len(records)

        scored: list[tuple[float, int, RunMemoryRecord]] = []
        for idx, rec in enumerate(records):
            sim = 0.0
            if character_index > 0 and rec.character_index == character_index:
                sim += 4.0
            elif character_index == 0 or rec.character_index == 0:
                sim += 0.8
            sim += max(0.0, 2.0 - 0.5 * abs(int(difficulty) - int(rec.difficulty)))
            sim += 4.0 * _jaccard(cur_inf_set, set(rec.informants))
            sim += 2.0 * _jaccard(cur_hand_set, set(rec.upgraded_hands.keys()))
            # 越新的对局微幅加权，确保版本/打法演进被优先参考
            sim += 0.3 * ((idx + 1) / float(max(1, n)))
            # 高分通关略微加权，避免低质量混局盖过成熟成型局
            if rec.victory and rec.max_single_hand >= 2000:
                sim += 0.35
            scored.append((sim, idx, rec))

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        cap = max(1, int(limit))
        if cap == 1:
            return [scored[0][2]]

        wins_pool = [item for item in scored if item[2].victory]
        loss_pool = [item for item in scored if not item[2].victory]

        picked: list[tuple[float, int, RunMemoryRecord]] = []
        # 优先最多 2 条相似胜利经验 + 1 条相似失败教训（若不足则由另一池按相似度补足）
        max_wins = max(1, cap - 1)
        picked.extend(wins_pool[:max_wins])
        if loss_pool and len(picked) < cap:
            picked.append(loss_pool[0])

        picked_ids = {item[1] for item in picked}
        for item in scored:
            if len(picked) >= cap:
                break
            if item[1] not in picked_ids:
                picked.append(item)
                picked_ids.add(item[1])

        picked.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [item[2] for item in picked[:cap]]


def format_memories_for_prompt(records: Sequence[RunMemoryRecord]) -> list[str]:
    """将检索出的历史对局列表转换为发送给 LLM 的极简高密度中文摘要数组（大幅降低输入 Token 费用）。"""
    return [r.to_compact_line() for r in records]
