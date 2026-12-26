"""LottoLab 一键启动入口"""
import uvicorn

from backend.database import count_draws, init_db
from backend.fetcher import sync_lottery


def main() -> None:
    init_db()
    for code in ("ssq", "dlt"):
        if count_draws(code) < 50:
            print(f"[LottoLab] 正在首次同步 {code.upper()} 近 500 期官方开奖数据...")
            res = sync_lottery(code, 500)
            print(f"[LottoLab] 同步完成: {res}")
    print("[LottoLab] 服务启动于 http://127.0.0.1:8787")
    uvicorn.run("backend.app:app", host="127.0.0.1", port=8787, reload=False)


if __name__ == "__main__":
    main()
