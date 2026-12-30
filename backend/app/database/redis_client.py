"""
Async Redis client for caching, customer profiles, temporary tx state, and rate limiting.
Includes a transparent in-memory fallback when Redis daemon is unreachable in local/test mode.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections import defaultdict
from typing import Any

import redis.asyncio as aioredis

from backend.app.core.config import get_settings

logger = logging.getLogger("sentinel.redis")


class RedisService:
    """Wrapper around async Redis with honest health state and local fallback."""

    def __init__(self, redis_url: str | None = None) -> None:
        self.redis_url = redis_url or get_settings().redis_url
        self._client: aioredis.Redis | None = None
        self._is_connected: bool = False
        self._last_error: str | None = None
        self._last_failure_ts: float = 0.0
        self._reconnect_cooldown_seconds: float = 10.0
        # Bounded local in-memory fallback structures for dev/tests when Redis daemon is stopped
        self._mem_kv: dict[str, tuple[str, float | None]] = {}
        self._mem_rate: dict[str, list[float]] = defaultdict(list)
        self._mem_lock = asyncio.Lock()
        self._max_mem_entries: int = 10_000

    def _sweep_mem_kv(self, now: float) -> None:
        expired = [k for k, (_, exp) in self._mem_kv.items() if exp is not None and now > exp]
        for k in expired:
            self._mem_kv.pop(k, None)
        while len(self._mem_kv) >= self._max_mem_entries:
            oldest_key = next(iter(self._mem_kv))
            self._mem_kv.pop(oldest_key, None)

    def _sweep_mem_rate(self, cutoff: float) -> None:
        stale = [k for k, ts_list in self._mem_rate.items() if not ts_list or ts_list[-1] <= cutoff]
        for k in stale:
            self._mem_rate.pop(k, None)
        while len(self._mem_rate) >= self._max_mem_entries:
            oldest_key = next(iter(self._mem_rate))
            self._mem_rate.pop(oldest_key, None)

    async def connect(self) -> bool:
        try:
            self._client = aioredis.from_url(
                self.redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=0.35,
                socket_timeout=0.5,
            )
            await self._client.ping()
            self._is_connected = True
            self._last_error = None
            self._last_failure_ts = 0.0
            return True
        except Exception as exc:
            self._is_connected = False
            self._last_error = str(exc)
            self._last_failure_ts = time.monotonic()
            logger.warning("Redis unavailable (%s); using local in-memory fallback cache/limiter.", exc)
            return False

    async def close(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None
            self._is_connected = False

    @property
    def status(self) -> dict[str, Any]:
        return {
            "connected": self._is_connected,
            "mode": "redis" if self._is_connected else "in_memory_fallback",
            "last_error": self._last_error,
        }

    async def ping(self) -> bool:
        if (
            not self._is_connected
            and self._last_failure_ts > 0.0
            and (time.monotonic() - self._last_failure_ts) < self._reconnect_cooldown_seconds
        ):
            return False
        if self._client is None:
            return await self.connect()
        try:
            await self._client.ping()
            self._is_connected = True
            self._last_error = None
            self._last_failure_ts = 0.0
            return True
        except Exception as exc:
            self._is_connected = False
            self._last_error = str(exc)
            self._last_failure_ts = time.monotonic()
            return False

    async def get_json(self, key: str) -> Any | None:
        if self._is_connected and self._client is not None:
            try:
                raw = await self._client.get(key)
                return json.loads(raw) if raw else None
            except Exception:
                self._is_connected = False
        entry = self._mem_kv.get(key)
        if not entry:
            return None
        val, expires_at = entry
        if expires_at is not None and time.time() > expires_at:
            self._mem_kv.pop(key, None)
            return None
        return json.loads(val)

    async def set_json(self, key: str, value: Any, ttl_seconds: int = 300) -> None:
        payload = json.dumps(value, default=str)
        if self._is_connected and self._client is not None:
            try:
                await self._client.set(key, payload, ex=ttl_seconds)
                return
            except Exception:
                self._is_connected = False
        now = time.time()
        if len(self._mem_kv) >= self._max_mem_entries or (len(self._mem_kv) and len(self._mem_kv) % 256 == 0):
            self._sweep_mem_kv(now)
        self._mem_kv[key] = (payload, now + ttl_seconds if ttl_seconds > 0 else None)

    async def delete(self, key: str) -> None:
        if self._is_connected and self._client is not None:
            try:
                await self._client.delete(key)
                return
            except Exception:
                self._is_connected = False
        self._mem_kv.pop(key, None)

    async def invalidate_customer_cache(self, customer_code: str) -> None:
        """Invalidate cached customer profile and overview caches cleanly."""
        await self.delete(f"customer:profile:{customer_code}")
        await self.delete("analytics:overview")

    async def invalidate_model_cache(self) -> None:
        """Invalidate cached model performance payload after promotion or training sync."""
        await self.delete("models:performance")

    async def append_tx_state(
        self, customer_id: str, tx_snapshot: dict[str, Any], ttl_seconds: int = 86400
    ) -> list[dict[str, Any]]:
        """Atomically append temporary recent customer transaction state (24h window, max 50)."""
        key = f"tx:state:{customer_id}"
        list_key = f"tx:state:list:{customer_id}"
        if self._is_connected and self._client is not None:
            try:
                encoded = json.dumps(tx_snapshot, default=str)
                pipe = self._client.pipeline()
                pipe.rpush(list_key, encoded)
                pipe.ltrim(list_key, -50, -1)
                pipe.expire(list_key, ttl_seconds)
                pipe.lrange(list_key, 0, -1)
                results = await pipe.execute()
                parsed = [json.loads(item) for item in (results[3] or [])]
                await self._client.set(key, json.dumps(parsed, default=str), ex=ttl_seconds)
                return parsed
            except Exception:
                self._is_connected = False

        async with self._mem_lock:
            history = await self.get_json(key) or []
            history.append(tx_snapshot)
            history = history[-50:]
            await self.set_json(key, history, ttl_seconds=ttl_seconds)
            return history

    async def check_rate_limit(
        self, identifier: str, max_requests: int, window_seconds: int
    ) -> tuple[bool, int]:
        """Sliding-window rate limiter returning (allowed, remaining_quota) without polluting on rejected hits."""
        now = time.time()
        key = f"ratelimit:{identifier}"
        if self._is_connected and self._client is not None:
            try:
                pipe = self._client.pipeline()
                cutoff = now - window_seconds
                pipe.zremrangebyscore(key, 0, cutoff)
                pipe.zcard(key)
                results = await pipe.execute()
                count = int(results[1])
                if count >= max_requests:
                    return False, 0
                pipe2 = self._client.pipeline()
                pipe2.zadd(key, {f"{now:.6f}:{uuid.uuid4().hex[:8]}": now})
                pipe2.expire(key, window_seconds + 5)
                await pipe2.execute()
                return True, max(max_requests - (count + 1), 0)
            except Exception:
                self._is_connected = False

        async with self._mem_lock:
            cutoff = now - window_seconds
            if len(self._mem_rate) >= self._max_mem_entries or (len(self._mem_rate) and len(self._mem_rate) % 256 == 0):
                self._sweep_mem_rate(cutoff)
            timestamps = [t for t in self._mem_rate[key] if t > cutoff]
            if len(timestamps) >= max_requests:
                self._mem_rate[key] = timestamps
                return False, 0
            timestamps.append(now)
            self._mem_rate[key] = timestamps
            return True, max(max_requests - len(timestamps), 0)


redis_service = RedisService()
