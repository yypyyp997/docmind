"""批次十一 ACL：档位枚举与分组白名单纯函数 + 钥匙档位映射校验器（config/settings.py）。

不连库、不调外部服务：groups_for_clearance 是纯函数；Settings 校验器
直接以 kwargs 构造实例验证。_env_file=None 脱离 .env 文件，monkeypatch
摘掉 API_KEY_CLEARANCES 环境变量——pytest 收集阶段其他测试模块的
load_dotenv() 会把 .env 灌进进程环境，而环境变量优先级高于一切源。
（两道都要拆，才算与本地环境真正解耦——批次十二修正）
"""
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import CLEARANCE_ORDER, Settings, groups_for_clearance


def test_clearance_order_defined():
    """档位枚举：低 → 高三档（public/team/restricted）"""
    assert CLEARANCE_ORDER == ("public", "team", "restricted")


def test_groups_none_means_no_filter():
    """None = 不过滤（评估 harness 与 ACL 关闭形态）"""
    assert groups_for_clearance(None) is None


def test_groups_public_only_public():
    assert groups_for_clearance("public") == ["public"]


def test_groups_team_includes_public():
    """层级包含：team 档可见 public+team"""
    assert groups_for_clearance("team") == ["public", "team"]


def test_groups_restricted_means_no_filter():
    """restricted 满档 = 全量不过滤（None）——主钥匙与 MCP 第一方向后兼容现行为"""
    assert groups_for_clearance("restricted") is None


def test_groups_unknown_clearance_fails_safe_to_public():
    """未知档位 fail-safe 归 public（宁可少看不可多看）"""
    assert groups_for_clearance("root") == ["public"]
    assert groups_for_clearance("") == ["public"]


def test_settings_accepts_valid_clearance_map(monkeypatch):
    monkeypatch.delenv("API_KEY_CLEARANCES", raising=False)
    s = Settings(_env_file=None, API_KEY_CLEARANCES={"k-team": "team", "k-pub": "public"})
    assert s.API_KEY_CLEARANCES == {"k-team": "team", "k-pub": "public"}


def test_settings_rejects_unknown_level(monkeypatch):
    """档位枚举白名单：admin 之类未知档位启动即报错（配置错误不过夜）"""
    monkeypatch.delenv("API_KEY_CLEARANCES", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, API_KEY_CLEARANCES={"k": "admin"})


def test_settings_rejects_empty_key(monkeypatch):
    """空钥匙拒绝：空串可被匿名请求利用（认证空串守卫之外的第二道闸）"""
    monkeypatch.delenv("API_KEY_CLEARANCES", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, API_KEY_CLEARANCES={"": "team"})


def test_settings_defaults_empty_map_and_acl_on(monkeypatch):
    """默认（脱离 .env 与进程环境变量）：映射为空，ACL 总开关打开"""
    monkeypatch.delenv("API_KEY_CLEARANCES", raising=False)
    s = Settings(_env_file=None)
    assert s.API_KEY_CLEARANCES == {}
    assert s.ACL_ENABLED is True
