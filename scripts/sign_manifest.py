"""SilverRoutine 更新清单 Ed25519 离线签名与密钥生成工具（零外部依赖）。

用法示例：
  1) 本地生成一对密钥（公钥写入 src/svhp/config.py 的 UPDATE_MANIFEST_PUBLIC_KEY_HEX，
     私钥种子配置到 GitHub 仓库 Secrets: SVHP_UPDATE_SIGNING_KEY）：
       uv run python -X utf8 scripts/sign_manifest.py keygen

  2) 对 update-manifest.json 生成十六进制签名文件（默认输出 <file>.sig）：
       uv run python -X utf8 scripts/sign_manifest.py sign dist/update-manifest.json

  3) 校验签名文件：
       uv run python -X utf8 scripts/sign_manifest.py verify dist/update-manifest.json --pubkey <64位hex>
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from svhp.ed25519_verify import generate_keypair, public_key_from_seed, sign_bytes, verify_hex_signature  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SilverRoutine 更新清单 Ed25519 签名工具")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("keygen", help="生成新的 Ed25519 密钥对（十六进制输出）")

    p_sign = sub.add_parser("sign", help="对指定清单文件生成 .sig 签名")
    p_sign.add_argument("manifest", type=Path, help="待签名的 update-manifest.json 路径")
    p_sign.add_argument("--out", type=Path, default=None, help="签名输出路径（默认 <manifest>.sig）")
    p_sign.add_argument(
        "--seed-hex",
        default="",
        help="64 位十六进制私钥种子（默认读取环境变量 SVHP_UPDATE_SIGNING_KEY）",
    )
    p_sign.add_argument(
        "--check-pubkey",
        default="",
        help="可选：校验私钥派生的公钥必须与指定 64 位十六进制公钥一致（防止密钥错配发版）",
    )

    p_verify = sub.add_parser("verify", help="校验清单签名")
    p_verify.add_argument("manifest", type=Path, help="清单路径")
    p_verify.add_argument("--sig", type=Path, default=None, help="签名路径（默认 <manifest>.sig）")
    p_verify.add_argument("--pubkey", required=True, help="64 位十六进制公钥")

    args = parser.parse_args(argv)
    if args.cmd == "keygen":
        seed, pub = generate_keypair()
        print("私钥种子（请保密，填入 GitHub Secrets SVHP_UPDATE_SIGNING_KEY）：")
        print(seed.hex())
        print("\n公钥（写入 src/svhp/config.py 的 UPDATE_MANIFEST_PUBLIC_KEY_HEX）：")
        print(pub.hex())
        return 0

    if args.cmd == "sign":
        seed_hex = (args.seed_hex or os.environ.get("SVHP_UPDATE_SIGNING_KEY", "")).strip()
        if len(seed_hex) != 64:
            raise SystemExit("缺少合法的 64 位十六进制私钥种子（--seed-hex 或环境变量 SVHP_UPDATE_SIGNING_KEY）")
        seed = bytes.fromhex(seed_hex)
        derived_pub = public_key_from_seed(seed).hex()
        want_pub = str(args.check_pubkey or "").strip().lower()
        if want_pub and derived_pub != want_pub:
            raise SystemExit(
                f"私钥与客户端内置公钥不匹配！派生公钥={derived_pub}，期望公钥={want_pub}"
            )
        data = args.manifest.read_bytes()
        sig = sign_bytes(seed, data).hex()
        out_path = args.out or Path(f"{args.manifest}.sig")
        out_path.write_text(sig + "\n", encoding="utf-8")
        print(f"已生成签名：{out_path}（公钥前 12 位：{derived_pub[:12]}…）")
        return 0

    if args.cmd == "verify":
        sig_path = args.sig or Path(f"{args.manifest}.sig")
        ok = verify_hex_signature(args.pubkey, args.manifest.read_bytes(), sig_path.read_text(encoding="utf-8"))
        if not ok:
            raise SystemExit("签名验证失败！")
        print("签名验证通过。")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
