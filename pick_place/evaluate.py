"""Evaluation entry point skeleton for TERM_PROJECT.pdf (10 trials, Seed 0~9).

TODO: 정책 로드 및 단일 무편집 시뮬레이션 영상 녹화(회차·Seed·시간·성공률 표시) 연결.
"""

from __future__ import annotations

from .env import PickPlaceEnv


def main() -> None:
    env = PickPlaceEnv()
    seeds = env.full_config["evaluation"]["seeds"]
    print(f"Loaded PickPlaceEnv skeleton. Configured evaluation seeds: {seeds}")
    print("TODO: Connect trained policy rollout and video recording.")
    env.close()


if __name__ == "__main__":
    main()
