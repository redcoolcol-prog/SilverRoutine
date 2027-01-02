"""主控预设注册表，顺序与设置界面一致。

新增角色时，在本目录继承 Rotation，声明唯一的 key 和中文 label，实现 step，
在此导入并加入 _ROLES。简单循环参考 common.py，有专属资源条的角色参考 detective.py。
需要独立选卡、购物偏好时，在 profiles.py 中添加同名构筑，否则自动沿用通用构筑。
"""

from .actions import CombatActions, Rotation
from .cinderella import Cinderella
from .common import General, HeavyLoop
from .detective import DetectiveRotation

_ROLES: tuple[type[Rotation], ...] = (General, Cinderella, HeavyLoop, DetectiveRotation)
COMBAT_PRESETS = {role.key: role for role in _ROLES}
if len(COMBAT_PRESETS) != len(_ROLES):
    raise ValueError("旅馆主控预设 ID 重复")


def create_rotation(preset: str, selected_cards: tuple[str, ...] = ()) -> Rotation:
    """每场独立计算连招进度和冷却，只继承本轮已选的卡片。"""
    rotation = COMBAT_PRESETS[preset]()
    for text in selected_cards:
        rotation.on_card(text)
    return rotation


__all__ = ["COMBAT_PRESETS", "CombatActions", "Rotation", "create_rotation"]
