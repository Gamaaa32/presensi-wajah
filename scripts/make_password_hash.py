"""Print a bcrypt hash for ADMIN_PASSWORD_HASH in .env.

Usage (Windows: .venv/Scripts/python, macOS: .venv/bin/python): python scripts/make_password_hash.py
"""

import getpass
import sys

import bcrypt

BCRYPT_MAX_BYTES = 72  # bcrypt ignores everything after 72 bytes, so refuse longer passwords


def main() -> int:
    password = getpass.getpass("Password admin: ")
    confirm = getpass.getpass("Ulangi password: ")

    if not password:
        print("Password tidak boleh kosong.", file=sys.stderr)
        return 1
    if password != confirm:
        print("Kedua password tidak sama.", file=sys.stderr)
        return 1
    encoded = password.encode("utf-8")
    if len(encoded) > BCRYPT_MAX_BYTES:
        print(f"Password terlalu panjang (maksimal {BCRYPT_MAX_BYTES} byte).", file=sys.stderr)
        return 1

    hashed = bcrypt.hashpw(encoded, bcrypt.gensalt()).decode("ascii")
    print()
    print("Salin baris berikut ke file .env:")
    print(f"ADMIN_PASSWORD_HASH={hashed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
