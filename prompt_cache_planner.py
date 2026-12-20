#!/usr/bin/env python3
"""Prompt cache planner.

Answers one question before you restructure a prompt: given the shape of
your prompt (how much of it is a stable prefix, how much changes every
call), your call volume, and your provider's prices, does prompt caching
pay, and how many cache hits do you need before it does?

It also reads a provider usage object (Anthropic or OpenAI shape) and
tells you whether a cache hit actually happened, because the only proof
of a hit is the usage fields in the response.

No prices are baked in. Providers change them and they differ by model,
so every price is an input. Prices are per 1M tokens, in whatever
currency you pass in.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass

MILLION = 1_000_000


@dataclass
class PromptShape:
    system_tokens: int = 0
    tools_tokens: int = 0
    history_tokens: int = 0
    user_tokens: int = 0

    @property
    def cacheable_tokens(self) -> int:
        """The stable prefix: everything that is identical across calls
        and sits before the part that changes."""
        return self.system_tokens + self.tools_tokens + self.history_tokens

    @property
    def total_tokens(self) -> int:
        return self.cacheable_tokens + self.user_tokens


@dataclass
class Prices:
    """Per 1M tokens. cache_write defaults to the plain input price,
    which matches providers that charge no write premium."""

    input_per_mtok: float
    cache_read_per_mtok: float
    cache_write_per_mtok: float | None = None

    @property
    def write(self) -> float:
        return self.input_per_mtok if self.cache_write_per_mtok is None else self.cache_write_per_mtok


@dataclass
class Plan:
    shape: PromptShape
    prices: Prices
    calls_per_day: float
    hit_rate: float = 0.9
    writes_per_day: float = 1.0
    days: int = 30

    def validate(self) -> None:
        if self.shape.total_tokens <= 0:
            raise ValueError("prompt has zero tokens; pass at least one token count")
        if min(
            self.shape.system_tokens,
            self.shape.tools_tokens,
            self.shape.history_tokens,
            self.shape.user_tokens,
        ) < 0:
            raise ValueError("token counts cannot be negative")
        if self.calls_per_day <= 0:
            raise ValueError("calls_per_day must be positive")
        if not 0.0 <= self.hit_rate <= 1.0:
            raise ValueError("hit_rate must be between 0 and 1")
        if self.writes_per_day < 0:
            raise ValueError("writes_per_day cannot be negative")
        if self.hit_rate * self.calls_per_day + self.writes_per_day > self.calls_per_day + 1e-9:
            raise ValueError(
                "hit_rate * calls_per_day + writes_per_day exceeds calls_per_day: "
                "a call cannot both read and write the same prefix"
            )
        if self.prices.input_per_mtok < 0 or self.prices.cache_read_per_mtok < 0 or self.prices.write < 0:
            raise ValueError("prices cannot be negative")

    @property
    def hit_calls_per_day(self) -> float:
        return self.hit_rate * self.calls_per_day

    @property
    def miss_calls_per_day(self) -> float:
        return self.calls_per_day - self.hit_calls_per_day - self.writes_per_day

    def uncached_cost_per_day(self) -> float:
        return self.calls_per_day * self.shape.total_tokens * self.prices.input_per_mtok / MILLION

    def cached_cost_per_day(self) -> float:
        c = self.shape.cacheable_tokens
        p = self.prices
        prefix = (
            self.writes_per_day * c * p.write
            + self.hit_calls_per_day * c * p.cache_read_per_mtok
            + self.miss_calls_per_day * c * p.input_per_mtok
        )
        volatile = self.calls_per_day * self.shape.user_tokens * p.input_per_mtok
        return (prefix + volatile) / MILLION

    def savings_per_day(self) -> float:
        return self.uncached_cost_per_day() - self.cached_cost_per_day()

    def break_even_hits(self) -> float | None:
        """Cache-read calls needed to offset the write premium.

        Returns 0.0 when writes cost no more than plain input (nothing
        to offset), and None when a read never saves anything.
        """
        c = self.shape.cacheable_tokens
        if c == 0:
            return None
        saving_per_hit = c * (self.prices.input_per_mtok - self.prices.cache_read_per_mtok) / MILLION
        if saving_per_hit <= 0:
            return None
        write_premium = self.writes_per_day * c * (self.prices.write - self.prices.input_per_mtok) / MILLION
        if write_premium <= 0:
            return 0.0
        return write_premium / saving_per_hit

    def break_even_calls_per_day(self) -> float | None:
        """Daily call volume at which caching starts paying, holding the
        hit rate and writes per day fixed. None if it never pays."""
        c = self.shape.cacheable_tokens
        if c == 0 or self.hit_rate == 0:
            return None
        saving_per_hit = c * (self.prices.input_per_mtok - self.prices.cache_read_per_mtok) / MILLION
        if saving_per_hit <= 0:
            return None
        write_premium = self.writes_per_day * c * (self.prices.write - self.prices.input_per_mtok) / MILLION
        if write_premium <= 0:
            return 0.0
        return write_premium / (self.hit_rate * saving_per_hit)

    def checklist(self) -> list[str]:
        items: list[str] = []
        c = self.shape.cacheable_tokens
        total = self.shape.total_tokens
        if c == 0:
            items.append(
                "Nothing is in the stable prefix yet. Move instructions, tool "
                "definitions and reference material ahead of the per-call content."
            )
        if 0 < c < 1024:
            items.append(
                f"Stable prefix is {c} tokens. OpenAI only caches prompts of 1024 "
                "tokens or more, and Anthropic has a model-dependent minimum. "
                "Below the minimum the request runs normally and caches nothing, "
                "with no error. Check the usage fields to confirm."
            )
        if total and self.shape.user_tokens / total > 0.5:
            items.append(
                "More than half the prompt changes every call, so even a perfect "
                "hit rate leaves most of the bill untouched. Look for repeated "
                "context hiding inside the per-call part and hoist it into the prefix."
            )
        items.append(
            "Order static first: tool definitions, then system instructions and "
            "examples, then conversation history, then the new user turn last."
        )
        items.append(
            "Keep the prefix byte-identical across calls. A timestamp, request id, "
            "user name or reordered tool list near the front invalidates everything "
            "after it. Put per-request values in the final message or in metadata."
        )
        items.append(
            "Append to history, never rewrite it. Editing or summarising an early "
            "turn changes the prefix and every later token misses."
        )
        if self.prices.write > self.prices.input_per_mtok:
            items.append(
                "Your provider charges a write premium, so a prefix that is written "
                "and never re-read costs more than no caching. Match the TTL to "
                "your call cadence instead of paying for the longest window."
            )
        if self.calls_per_day < 24:
            items.append(
                "Call volume is low. If calls arrive further apart than the cache "
                "lifetime, most calls pay a write and few collect a read. Either "
                "batch calls closer together or use a longer TTL where offered."
            )
        items.append(
            "Verify with usage fields, not vibes: Anthropic reports "
            "cache_read_input_tokens and cache_creation_input_tokens, OpenAI "
            "reports cached_tokens inside the usage details. Log them per request."
        )
        return items

    def report(self) -> dict:
        self.validate()
        uncached = self.uncached_cost_per_day()
        cached = self.cached_cost_per_day()
        savings = uncached - cached
        be_hits = self.break_even_hits()
        be_calls = self.break_even_calls_per_day()
        return {
            "cacheable_tokens": self.shape.cacheable_tokens,
            "volatile_tokens": self.shape.user_tokens,
            "total_tokens": self.shape.total_tokens,
            "calls_per_day": self.calls_per_day,
            "hit_rate": self.hit_rate,
            "writes_per_day": self.writes_per_day,
            "uncached_cost_per_day": round(uncached, 6),
            "cached_cost_per_day": round(cached, 6),
            "savings_per_day": round(savings, 6),
            "savings_percent": round(100 * savings / uncached, 4) if uncached else 0.0,
            "savings_over_days": round(savings * self.days, 6),
            "days": self.days,
            "break_even_hits": None if be_hits is None else round(be_hits, 4),
            "break_even_hits_rounded_up": None if be_hits is None else math.ceil(be_hits),
            "break_even_calls_per_day": None if be_calls is None else round(be_calls, 4),
            "verdict": (
                "caching pays at this volume" if savings > 0
                else "caching does not pay at this volume and hit rate"
            ),
            "checklist": self.checklist(),
        }


def check_usage(usage: dict) -> dict:
    """Interpret an Anthropic or OpenAI usage object.

    Accepts the usage dict itself or a full response dict containing one.
    """
    if "usage" in usage and isinstance(usage["usage"], dict):
        usage = usage["usage"]

    if "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:
        read = int(usage.get("cache_read_input_tokens") or 0)
        created = int(usage.get("cache_creation_input_tokens") or 0)
        plain = int(usage.get("input_tokens") or 0)
        total = read + created + plain
        return {
            "provider_shape": "anthropic",
            "cache_read_tokens": read,
            "cache_write_tokens": created,
            "uncached_input_tokens": plain,
            "total_input_tokens": total,
            "hit_ratio": round(read / total, 4) if total else 0.0,
            "hit": read > 0,
            "note": (
                "cache_read_input_tokens is above zero: the prefix was reused."
                if read > 0 else
                "No cache read. If cache_creation_input_tokens is also zero, "
                "nothing was cached, commonly because the prefix is below the "
                "model minimum. If creation is above zero, this call wrote the "
                "cache and a later identical prefix should read it."
            ),
        }

    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    if "cached_tokens" in details or "cache_write_tokens" in details or "prompt_tokens" in usage or "input_tokens" in usage:
        cached = int(details.get("cached_tokens") or 0)
        written = int(details.get("cache_write_tokens") or 0)
        total = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        return {
            "provider_shape": "openai",
            "cache_read_tokens": cached,
            "cache_write_tokens": written,
            "uncached_input_tokens": max(total - cached, 0),
            "total_input_tokens": total,
            "hit_ratio": round(cached / total, 4) if total else 0.0,
            "hit": cached > 0,
            "note": (
                "cached_tokens is above zero: part of the prefix was reused."
                if cached > 0 else
                "cached_tokens is zero: no hit. Common causes are a prompt under "
                "1024 tokens, a changed early token, or the cache entry expiring "
                "or landing on a different machine."
            ),
        }

    raise ValueError(
        "unrecognised usage shape: expected Anthropic cache_read_input_tokens "
        "or OpenAI prompt_tokens_details.cached_tokens"
    )


def _money(value: float) -> str:
    return f"{value:,.4f}"


def print_plan(report: dict) -> None:
    print("Prompt cache plan")
    print(f"  stable prefix (cacheable): {report['cacheable_tokens']:,} tokens")
    print(f"  per-call (volatile):       {report['volatile_tokens']:,} tokens")
    print(f"  calls/day: {report['calls_per_day']:g}  assumed hit rate: {report['hit_rate']:.0%}  writes/day: {report['writes_per_day']:g}")
    print()
    print(f"  uncached cost/day: {_money(report['uncached_cost_per_day'])}")
    print(f"  cached cost/day:   {_money(report['cached_cost_per_day'])}")
    print(f"  savings/day:       {_money(report['savings_per_day'])} ({report['savings_percent']:.1f}%)")
    print(f"  savings over {report['days']} days: {_money(report['savings_over_days'])}")
    print()
    if report["break_even_hits"] is None:
        print("  break-even: never, a cache read saves nothing at these prices")
    elif report["break_even_hits"] == 0:
        print("  break-even: immediate, writes carry no premium over plain input")
    else:
        print(
            f"  break-even: {report['break_even_hits_rounded_up']} cache-hit call(s) "
            f"to offset the write premium"
            + (
                f", about {report['break_even_calls_per_day']:g} calls/day at this hit rate"
                if report["break_even_calls_per_day"] is not None else ""
            )
        )
    print(f"  verdict: {report['verdict']}")
    print()
    print("Restructure checklist")
    for item in report["checklist"]:
        print(f"  - {item}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prompt-cache-planner",
        description="Work out whether prompt caching pays for your prompt shape, and verify real cache hits from usage fields.",
    )
    sub = parser.add_subparsers(dest="command")

    plan = sub.add_parser("plan", help="cost, break-even and checklist for a prompt shape")
    plan.add_argument("--system-tokens", type=int, default=0)
    plan.add_argument("--tools-tokens", type=int, default=0)
    plan.add_argument("--history-tokens", type=int, default=0, help="stable conversation history resent each call")
    plan.add_argument("--user-tokens", type=int, default=0, help="per-call content that changes every request")
    plan.add_argument("--calls-per-day", type=float, required=True)
    plan.add_argument("--input-price", type=float, required=True, help="plain input price per 1M tokens")
    plan.add_argument("--cache-read-price", type=float, required=True, help="cache read (hit) price per 1M tokens")
    plan.add_argument("--cache-write-price", type=float, default=None,
                      help="cache write price per 1M tokens (default: same as input price)")
    plan.add_argument("--hit-rate", type=float, default=0.9,
                      help="share of calls that read the cache, 0 to 1 (default 0.9)")
    plan.add_argument("--writes-per-day", type=float, default=1.0,
                      help="calls per day that write or rewrite the cache (default 1)")
    plan.add_argument("--days", type=int, default=30)
    plan.add_argument("--json", action="store_true", help="print JSON instead of text")

    check = sub.add_parser("check-usage", help="did this response actually hit the cache?")
    check.add_argument("file", help="JSON file with a usage object or full response, or - for stdin")
    check.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "check-usage":
            raw = sys.stdin.read() if args.file == "-" else open(args.file, encoding="utf-8").read()
            result = check_usage(json.loads(raw))
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                print(f"provider shape: {result['provider_shape']}")
                print(f"cache read tokens:  {result['cache_read_tokens']:,}")
                print(f"cache write tokens: {result['cache_write_tokens']:,}")
                print(f"uncached tokens:    {result['uncached_input_tokens']:,}")
                print(f"hit ratio: {result['hit_ratio']:.1%}  hit: {result['hit']}")
                print(result["note"])
            return 0
        if args.command == "plan":
            plan = Plan(
                shape=PromptShape(args.system_tokens, args.tools_tokens, args.history_tokens, args.user_tokens),
                prices=Prices(args.input_price, args.cache_read_price, args.cache_write_price),
                calls_per_day=args.calls_per_day,
                hit_rate=args.hit_rate,
                writes_per_day=args.writes_per_day,
                days=args.days,
            )
            report = plan.report()
            if args.json:
                print(json.dumps(report, indent=2))
            else:
                print_plan(report)
            return 0
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    build_parser().print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
