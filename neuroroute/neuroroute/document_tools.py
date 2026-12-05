"""Apply supported calculations and policy comparisons to retrieved evidence."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .retrieval import Hit
from .tools import CalcError, format_number, safe_eval

NUMBER = r"(?<![\d.])\d{1,12}(?:\.\d{1,6})?(?!\d|[.,]\d)"
MONEY = rf"(?P<currency>[₹$€£])\s*(?P<amount>{NUMBER})"
PLAN = r"[a-z][a-z0-9-]{0,29}"


@dataclass(frozen=True)
class DocumentAnswer:
    text: str
    operation: str
    citations: tuple[int, ...]

    @property
    def cited_text(self) -> str:
        return f"{self.text} {' '.join(f'[{number}]' for number in self.citations)}"


def _normalize(text: str) -> str:
    # Remove digit grouping while leaving separators between plan entries intact.
    text = re.sub(r"(?<=\d),(?=\d{2,3}(?!\d))", "", text)
    return " ".join(text.split())


def _amount(symbol: str, number: str | float) -> str:
    return symbol + format_number(float(number))


def _storage_answers(query: str, excerpts: list[tuple[int, Hit, str]]):
    storage_question = r"\bhow (?:many|much) (?:(?:extra|additional) (?:GB of )?|(?:GB of )?(?:extra|additional) )storage\b"
    if not re.search(storage_question, query, re.I):
        return
    budget = re.search(rf"{MONEY}\s*(?:per|a)\s+(?P<period>month|year)\b", query, re.I)
    if not budget:
        return
    for index, _, text in excerpts:
        for rate in re.finditer(rf"\b(?:extra|additional) storage costs?\s+{MONEY}\s+per GB per (?P<period>month|year)\b", text, re.I):
            if budget['currency'] != rate['currency'] or budget['period'].lower() != rate['period'].lower():
                continue
            if float(rate['amount']) <= 0:
                continue
            units = safe_eval(f"{budget['amount']} / {rate['amount']}")
            if units <= 0:
                continue
            symbol = budget['currency']
            price = _amount(symbol, rate['amount'])
            total = _amount(symbol, budget['amount'])
            yield DocumentAnswer(
                f"At {price} per GB per {rate['period'].lower()}, {total} buys {format_number(units)} GB of extra storage.",
                f"{total} ÷ {price} per GB", (index,),
            )


def _credit_answers(query: str, excerpts: list[tuple[int, Hit, str]]):
    if not re.search(r"\b(?:how much|what)\b[^?]*\bcredit\b", query, re.I):
        return
    uptime = re.search(rf"\buptime (?:fell to|dropped to|was|is|of)\s*({NUMBER})%", query, re.I)
    fee = re.search(rf"\bmonthly fee (?:is|of|was)\s*{MONEY}", query, re.I)
    if not uptime or not fee or not 0 <= float(uptime[1]) <= 100:
        return
    band_pattern = (
        rf"\bif (?:monthly )?uptime (?:is |falls )?below (?P<upper>{NUMBER})%"
        rf"(?: but (?:is )?at least (?P<lower>{NUMBER})%)?, "
        rf"(?:the )?credit is (?P<credit>{NUMBER})% of the monthly fee\b"
    )
    for index, _, text in excerpts:
        for band in re.finditer(band_pattern, text, re.I):
            lower, upper = float(band['lower'] or 0), float(band['upper'])
            if not (0 <= lower <= float(uptime[1]) < upper <= 100 and 0 <= float(band['credit']) <= 100):
                continue
            result = safe_eval(f"{fee['amount']} * ({band['credit']} / 100)")
            amount = _amount(fee['currency'], fee['amount'])
            percent = f"{format_number(float(band['credit']))}%"
            yield DocumentAnswer(
                f"At {format_number(float(uptime[1]))}% uptime, the cited tier gives a {percent} monthly fee credit. "
                f"{amount} × {percent} = {_amount(fee['currency'], result)}.",
                f"{amount} × {percent}", (index,),
            )


def _refund_answers(query: str, excerpts: list[tuple[int, Hit, str]]):
    elapsed = re.findall(rf"\b({NUMBER})\s+days?\s+ago\b", query, re.I)
    billing_terms = set(re.findall(r"\b(monthly|annual)\b", query.lower()))
    refund_question = re.search(r"\b(?:can (?:i|we)|am i|are we)\b[^?]*\brefund\b", query, re.I)
    if len(elapsed) != 1 or len(billing_terms) != 1 or not refund_question:
        return
    term = billing_terms.pop()
    for index, _, text in excerpts:
        for window in re.finditer(rf"\b{term} plans? can be refunded within ({NUMBER}) days of (?:the )?(first payment|purchase)\b", text, re.I):
            days, limit = format_number(float(elapsed[0])), format_number(float(window[1]))
            if float(elapsed[0]) > float(window[1]):
                answer = f"No. {days} days exceeds the {limit}-day {term} refund window from {window[2].lower()}."
            else:
                answer = f"{days} days is within the {limit}-day window from {window[2].lower()} under the {term} plan's timing rule."
            yield DocumentAnswer(answer, f"Compare {days} days with the {limit}-day refund window", (index,))


def _rate_limit_answers(query: str, excerpts: list[tuple[int, Hit, str]]):
    requested = re.search(rf"\b({NUMBER}) requests? (?:in (?:one|a|1) minute|per minute)\b", query, re.I)
    limit_question = re.search(r"\b(?:what happens|rate limit|throttl\w*|exceed\w*|allowed)\b", query, re.I)
    if not requested or not limit_question:
        return
    for index, _, text in excerpts:
        limits = re.search(r"\brate limits per minute:\s*([^.;]+)", text, re.I)
        if not limits:
            continue
        over_limit = re.search(r"\brequests over the limit receive HTTP (\d{3})\b( with a Retry-After header)?", text, re.I)
        for plan, maximum in re.findall(rf"\b({PLAN})\s+({NUMBER})\s+requests?\b", limits[1], re.I):
            if not re.search(rf"\b{re.escape(plan)}\b", query, re.I):
                continue
            count, limit = format_number(float(requested[1])), format_number(float(maximum))
            if float(requested[1]) > float(maximum):
                if not over_limit:
                    continue
                response = f"HTTP {over_limit[1]}"
                if over_limit[2]:
                    response += " with a Retry-After header"
                answer = f"{count} requests exceed the {plan} limit of {limit} per minute. Requests over that limit receive {response}."
            else:
                answer = f"{count} requests are within the {plan} limit of {limit} per minute."
            yield DocumentAnswer(answer, f"Compare {count} requests with the {limit}-per-minute limit", (index,))


def _overage_answers(query: str, excerpts: list[tuple[int, Hit, str]]):
    usage = re.search(rf"\b({NUMBER}) API calls (?:in (?:one|a|1) month|per month)\b", query, re.I)
    if not usage or not re.search(r"\boverage\b", query, re.I):
        return
    for index, hit, text in excerpts:
        plan = re.search(rf"\bthe ({PLAN}) plan\b", text, re.I)
        allowance = re.search(rf"\bincludes?\b[^.!?]*?({NUMBER}) API calls per month\b", text, re.I)
        if not plan or not allowance or not re.search(rf"\b{re.escape(plan[1])}\b", query, re.I):
            continue
        excess = max(0.0, safe_eval(f"{usage[1]} - {allowance[1]}"))
        for rate_index, rate_hit, rate_text in excerpts:
            if rate_hit.chunk.source != hit.chunk.source:
                continue
            pattern = rf"API calls beyond the plan limit are charged at {MONEY} per (?P<block>{NUMBER}) calls\b"
            for rate in re.finditer(pattern, rate_text, re.I):
                # Partial billing blocks require a rounding rule from the policy.
                if float(rate['block']) <= 0 or excess % float(rate['block']):
                    continue
                result = safe_eval(f"{excess} / {rate['block']} * {rate['amount']}")
                price = _amount(rate['currency'], rate['amount'])
                block = format_number(float(rate['block']))
                charges = _amount(rate['currency'], result)
                operation = f"{format_number(excess)} excess calls ÷ {block} × {price}"
                yield DocumentAnswer(f"{operation} = {charges} in overage charges.", operation, tuple(dict.fromkeys((index, rate_index))))


def _annual_answers(query: str, excerpts: list[tuple[int, Hit, str]]):
    if not re.search(r"\bhow much\b[^?]*\bper year\b", query, re.I) or not re.search(r"\bannual(?:ly)?\b", query, re.I):
        return
    for index, hit, text in excerpts:
        price_pattern = rf"\bthe (?P<plan>{PLAN}) plan costs {MONEY} per month\b"
        for monthly in re.finditer(price_pattern, text, re.I):
            if not re.search(rf"\b{re.escape(monthly['plan'])}\b", query, re.I):
                continue
            for term_index, term_hit, term_text in excerpts:
                if term_hit.chunk.source != hit.chunk.source:
                    continue
                term = re.search(rf"\bannual billing[^.!?]*?pay for ({NUMBER}) months and use the plan for 12 months\b", term_text, re.I)
                if not term or not 0 < float(term[1]) <= 12:
                    continue
                price = _amount(monthly['currency'], monthly['amount'])
                total = _amount(monthly['currency'], safe_eval(f"{monthly['amount']} * {term[1]}"))
                operation = f"{price} per month × {format_number(float(term[1]))} paid months"
                yield DocumentAnswer(f"{operation} = {total} per year.", operation, tuple(dict.fromkeys((index, term_index))))


def answer_with_document_tool(query: str, hits: list[Hit]) -> DocumentAnswer | None:
    if query.count('?') > 1:
        return None
    question = _normalize(query)
    excerpts = [(index, hit, _normalize(hit.chunk.text)) for index, hit in enumerate(hits, 1)]
    answers = {}
    rules = (_storage_answers, _credit_answers, _refund_answers, _rate_limit_answers, _overage_answers, _annual_answers)
    try:
        for rule in rules:
            for answer in rule(question, excerpts):
                answers.setdefault(answer.text, answer)
    except CalcError:
        return None
    # Conflicting passages and unmatched patterns follow the normal model route.
    return next(iter(answers.values())) if len(answers) == 1 else None
