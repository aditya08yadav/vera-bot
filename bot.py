"""
Vera message engine - magicpin AI Challenge.

Endpoints: POST /v1/context, POST /v1/tick, POST /v1/reply, GET /v1/healthz,
           GET /v1/metadata, POST /v1/teardown (optional)

How it works
  1. compose() builds a grounded draft from (category, merchant, trigger, customer)
     using per-trigger-kind templates. Every number comes from the pushed context.
  2. If LLM_API_KEY is set, the draft is polished by an LLM at temperature 0. The result is
     validated (no invented numbers, no taboo words, sane length) and falls back to
     the rule-based draft on any problem. No key = fully deterministic rule-based bot.
  3. /v1/reply handles auto-replies, hostility, intent hand-off, off-topic, and
     keeps conversation state so the same body is never sent twice.

Run:  uvicorn bot:app --host 0.0.0.0 --port 8080 --workers 1
(keep workers=1 because state lives in memory)
"""
import hashlib
import json
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI(title="Vera bot")
START = time.time()
LOCK = threading.RLock()

# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------
SCOPES = ("category", "merchant", "customer", "trigger")
CTX: Dict[str, Dict[str, dict]] = {s: {} for s in SCOPES}   # scope -> id -> {version, payload}
CONV: Dict[str, dict] = {}                                  # conversation_id -> state
USED_KEYS = set()                                           # suppression keys already sent
USED_DIGEST: Dict[str, set] = {}                            # merchant_id -> digest ids used
AUTO_SEEN: Dict[str, int] = {}                              # merchant|text -> count (across convs)
LLM_CACHE: Dict[str, Optional[dict]] = {}

LLM_KEY = os.getenv("LLM_API_KEY", "")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic").lower()   # anthropic | openai (OpenAI-compatible)
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1/chat/completions")
LLM_BUDGET_S = float(os.getenv("LLM_BUDGET_S", "9"))        # total LLM wall time per tick


def get_ctx(scope: str, cid: Optional[str]) -> Optional[dict]:
    if not cid:
        return None
    with LOCK:
        e = CTX[scope].get(cid)
        return e["payload"] if e else None


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
NOUN = {"dentists": "patients", "salons": "clients", "restaurants": "customers",
        "gyms": "members", "pharmacies": "customers"}
DELIVERABLE = {"dentists": "patient-ed WhatsApp", "salons": "client WhatsApp + post",
               "restaurants": "promo post + WhatsApp", "gyms": "member WhatsApp + post",
               "pharmacies": "customer WhatsApp note"}
SINGULAR = {"dentists": "dental clinic", "salons": "salon", "restaurants": "restaurant", "gyms": "gym", "pharmacies": "pharmacy"}
SVC_DEFAULT = {"dentists": "check-up", "salons": "visit", "restaurants": "visit", "gyms": "membership session", "pharmacies": "refill"}
EMOJI = {"dentists": "🦷", "salons": "💇", "restaurants": "🍽️", "gyms": "💪", "pharmacies": "💊"}
CTA_Q = {  # curiosity question per category for curious_ask_due
    "dentists": "which treatment are patients asking about most this week?",
    "salons": "which service is getting the most bookings this week?",
    "restaurants": "which dish is selling fastest this week?",
    "gyms": "which class or time slot is filling up fastest?",
    "pharmacies": "which product category is moving fastest this week?",
}


def humanize(s: Any) -> str:
    return str(s or "").replace("_", " ").strip()


def pct(x: Optional[float]) -> str:
    return f"{abs(x) * 100:.0f}%" if x is not None else ""


def fmt_date(iso: Optional[str]) -> str:
    try:
        d = datetime.fromisoformat(str(iso)[:10])
        return f"{d.day} {d.strftime('%b')}"
    except Exception:
        return str(iso or "")


def fmt_time(iso: Optional[str]) -> str:
    try:
        d = datetime.fromisoformat(str(iso))
        h = d.hour % 12 or 12
        return f"{h}{':%02d' % d.minute if d.minute else ''}{'pm' if d.hour >= 12 else 'am'}"
    except Exception:
        return ""


def shorten(s: str, n: int = 230) -> str:
    s = (s or "").strip()
    if len(s) <= n:
        return s
    cut = s[:n]
    p = max(cut.rfind(". "), cut.rfind("; "))
    return (cut[: p + 1] if p > 80 else cut.rsplit(" ", 1)[0] + "...").strip()


def is_hi(m: dict) -> bool:
    return "hi" in [x.lower() for x in (m.get("identity", {}).get("languages") or [])]


def salute(cat: dict, m: dict) -> str:
    ident = m.get("identity", {})
    n = ident.get("owner_first_name") or (ident.get("name", "there").split() or ["there"])[0]
    return f"Dr. {n}" if cat.get("slug") == "dentists" else n


def active_offers(m: dict) -> List[str]:
    return [o["title"] for o in m.get("offers", []) if o.get("status") == "active"]


def active_offer(m: dict) -> Optional[str]:
    a = active_offers(m)
    return a[0] if a else None


def expired_offer(m: dict) -> Optional[str]:
    for o in m.get("offers", []):
        if o.get("status") in ("expired", "paused"):
            return o["title"]
    return None


def suggest_offer(cat: dict, m: dict) -> Optional[str]:
    have = " ".join(o["title"].lower() for o in m.get("offers", []))
    for o in cat.get("offer_catalog", []):
        if o.get("type") == "service_at_price" and o["title"].lower() not in have:
            return o["title"]
    return None


def has_signal(m: dict, prefix: str) -> Optional[str]:
    for s in m.get("signals", []):
        if s.startswith(prefix):
            return s
    return None


def peer(cat: dict, key: str) -> Optional[float]:
    return (cat.get("peer_stats") or {}).get(key)


def ctr_line(cat: dict, m: dict) -> str:
    ctr, pc = m["performance"].get("ctr"), peer(cat, "avg_ctr")
    if ctr is None:
        return ""
    return f"CTR {ctr * 100:.1f}%" + (f" vs peer {pc * 100:.1f}%" if pc else "")


def perf_line(m: dict) -> str:
    p = m["performance"]
    return f"{p.get('views', 0):,} views, {p.get('calls', 0)} calls, {p.get('directions', 0)} directions in {p.get('window_days', 30)}d"


def pick_digest(cat: dict, t: dict, merchant_id: str, kinds: Optional[list] = None) -> Optional[dict]:
    items = cat.get("digest", []) or []
    pl = t.get("payload", {})
    tid = pl.get("top_item_id") or pl.get("digest_item_id") or pl.get("alert_id")
    for d in items:
        if d.get("id") == tid:
            return d
    used = USED_DIGEST.get(merchant_id, set())
    pool = [d for d in items if not kinds or d.get("kind") in kinds] or items
    for d in reversed(pool):                      # newest pushed items tend to be last
        if d.get("id") not in used:
            return d
    return pool[0] if pool else None


def trend_for(cat: dict, m: dict) -> Optional[dict]:
    city = (m.get("identity", {}).get("city") or "").lower()
    ts = cat.get("trend_signals") or []
    for x in ts:
        if city and city in x.get("query", "").lower():
            return x
    return ts[0] if ts else None


def lang_mix(c: dict) -> bool:
    lp = ((c.get("identity", {}) or {}).get("language_pref") or "en").lower()
    return lp == "hi" or "hi-en" in lp or "hindi" in lp


# ----------------------------------------------------------------------------
# Merchant-facing builders. Each returns dict(body, cta, rationale[, detail, action])
# ----------------------------------------------------------------------------
def b_research(cat, m, t, c):
    sal, slug = salute(cat, m), cat.get("slug")
    d = pick_digest(cat, t, m["merchant_id"], ["research", "trend", "tech"])
    if not d:
        return None
    n = f" ({d['trial_n']:,}-patient trial)" if d.get("trial_n") else ""
    agg = m.get("customer_aggregate", {})
    tie = ""
    if slug == "dentists" and d.get("patient_segment") == "high_risk_adults" and agg.get("high_risk_adult_count"):
        tie = f" That maps to the {agg['high_risk_adult_count']} high-risk adults in your records."
    elif d.get("actionable"):
        tie = f" Takeaway: {shorten(d['actionable'], 140)}"
    q = f"Want me to pull the summary and draft a {DELIVERABLE.get(slug, 'WhatsApp note')} you can share?"
    if is_hi(m):
        q += " Bhej dun?"
    body = f"{sal}, {d.get('source', 'this week')}: {d['title']}{n}. {shorten(d.get('summary', ''), 200)}{tie} {q}"
    return dict(body=body, cta="open_ended", digest=d.get("id"),
                rationale=f"Research digest ({d.get('source')}) matched to this merchant's cohort; offers a ready-to-share draft as the low-effort next step.",
                detail=f"{d['title']} ({d.get('source')}). {d.get('summary', '')} {d.get('actionable', '')}".strip(),
                action=f"the summary of {d['title']} plus a {DELIVERABLE.get(slug, 'WhatsApp note')} draft")


def b_regulation(cat, m, t, c):
    sal = salute(cat, m)
    d = pick_digest(cat, t, m["merchant_id"], ["compliance", "alert"])
    if not d:
        return None
    dl = fmt_date(t["payload"].get("deadline_iso"))
    when = "" if (not dl or str(t["payload"].get("deadline_iso", ""))[:10] in d.get("title", "")) else f" Effective {dl}."
    body = (f"{sal}, compliance heads-up - {d['title']} ({d.get('source')}).{when} {shorten(d.get('summary', ''), 220)} "
            f"Action: {shorten(d.get('actionable', 'review your setup before the deadline'), 120)}. "
            f"Want me to draft a 1-page checklist for you? Reply YES.")
    return dict(body=body, cta="binary_yes_stop", digest=d.get("id"),
                rationale="Regulatory change with a hard date and cited source; loss-aversion + ready checklist.",
                detail=f"{d['title']}. {d.get('summary', '')} {d.get('actionable', '')}",
                action="a 1-page compliance checklist")


def b_cde(cat, m, t, c):
    sal = salute(cat, m)
    d = pick_digest(cat, t, m["merchant_id"], ["cde"])
    if not d:
        return None
    pl = t["payload"]
    fee = humanize(pl.get("fee")) if pl.get("fee") else ""
    cr = f"{pl['credits']} CDE credits" if pl.get("credits") else "CDE credits"
    body = (f"{sal}, {d['title']} ({d.get('source')}) - {cr}" + (f", {fee}" if fee else "") + ". "
            f"{shorten(d.get('summary', ''), 160)} Want me to register you and add it to your calendar? Reply YES.")
    return dict(body=body, cta="binary_yes_stop", digest=d.get("id"),
                rationale="Time-bound CDE opportunity with credits and fee from the digest; single yes/no registration.",
                detail=f"{d['title']} - {d.get('summary', '')}", action="your registration for the session")


def parse_trend(x: str) -> str:
    mm = re.match(r"(.+?)_(?:demand_)?([+-]\d+)", str(x))
    return f"{humanize(mm.group(1))} {mm.group(2)}%" if mm else humanize(x)


def b_seasonal(cat, m, t, c):
    sal, slug = salute(cat, m), cat.get("slug")
    pl = t["payload"]
    trends = pl.get("trends") or []
    if trends:
        up = [parse_trend(x) for x in trends if "+" in str(x)][:3]
        down = [parse_trend(x) for x in trends if "-" in str(x)][:1]
        line = "Demand this season: " + ", ".join(up) + (f"; {down[0]} (dip)" if down else "") + "."
        extra = " Time to reset shelf space." if pl.get("shelf_action_recommended") else ""
        q = "Want me to draft a shelf-reset list + a seasonal-essentials WhatsApp for your customers?"
    else:
        beats = cat.get("seasonal_beats") or []
        b = beats[0] if beats else {}
        line = f"{b.get('month_range', 'This season')}: {b.get('note', 'demand is shifting')}."
        extra = ""
        o = active_offer(m)
        q = f"Want me to draft a campaign around your {o}?" if o else "Want me to draft a seasonal campaign for you?"
    body = f"{sal}, seasonal shift for {m['identity'].get('locality', 'your area')}: {line}{extra} {q}"
    return dict(body=body, cta="binary_yes_stop", rationale="Seasonal demand data from the trigger payload turned into a concrete stocking/campaign action.",
                detail=line, action="the draft")


def b_supply(cat, m, t, c):
    sal = salute(cat, m)
    pl = t["payload"]
    d = pick_digest(cat, t, m["merchant_id"], ["alert", "supply"])
    batches = ", ".join(pl.get("affected_batches") or [])
    agg = m.get("customer_aggregate", {})
    own = f" You have {agg['chronic_rx_count']} chronic-Rx customers on file - worth checking dispense logs for these batches." if agg.get("chronic_rx_count") else ""
    summ = shorten(d.get("summary", ""), 170) if d else ""
    body = (f"{sal}, urgent: {pl.get('molecule', 'a medicine')} batch alert" + (f" - {batches}" if batches else "") +
            (f" ({pl['manufacturer']})" if pl.get("manufacturer") else "") + f". {summ}{own} "
            f"Want me to draft the customer WhatsApp + replacement-pickup note? Reply YES.")
    return dict(body=body, cta="binary_yes_stop", digest=d.get("id") if d else None,
                rationale="Safety/recall alert with batch IDs from the trigger; urgency with a complete-workflow offer.",
                detail=f"{pl.get('molecule')} batches {batches}. {summ}", action="the customer note and pickup workflow")


def _dip_hints(cat, m):
    h = []
    s = has_signal(m, "stale_posts") or has_signal(m, "no_recent_post")
    if s and ":" in s:
        h.append(f"last Google post was {s.split(':')[1]} ago")
    if has_signal(m, "no_active_offers") or not active_offers(m):
        e = expired_offer(m)
        h.append(f"no live offer right now" + (f" ({e} ended)" if e else ""))
    if has_signal(m, "ctr_below_peer") and ctr_line(cat, m):
        h.append(ctr_line(cat, m))
    return h[:2]


def b_perf_dip(cat, m, t, c):
    sal = salute(cat, m)
    pl = t["payload"]
    metric, delta, window, base = pl.get("metric"), pl.get("delta_pct"), pl.get("window", "7d"), pl.get("vs_baseline")
    if metric is None or delta is None:
        d7 = m["performance"].get("delta_7d", {})
        cands = [(k.replace("_pct", ""), v) for k, v in d7.items() if v is not None]
        if not cands:
            return None
        metric, delta = min(cands, key=lambda kv: kv[1])
    hints = _dip_hints(cat, m)
    why = (" Likely contributors: " + "; ".join(hints) + ".") if hints else ""
    basepart = f" (baseline {base})" if base else ""
    fix = "a fresh Google post + a live offer" if hints else "a quick fix plan"
    body = (f"{sal}, your {humanize(metric)} are down {pct(delta)} over the last {window}{basepart}.{why} "
            f"Want me to draft {fix} so you can recover this week? Reply YES.")
    return dict(body=body, cta="binary_yes_stop",
                rationale="Internal perf dip with exact delta from the trigger/merchant data; ties it to fixable signals and offers a drafted fix.",
                detail=f"{humanize(metric)} {delta*100:+.0f}% over {window}.{why}", action=fix)


def b_perf_spike(cat, m, t, c):
    sal = salute(cat, m)
    pl = t["payload"]
    metric, delta, window = pl.get("metric"), pl.get("delta_pct"), pl.get("window", "7d")
    if metric is None or delta is None:
        d7 = m["performance"].get("delta_7d", {})
        cands = [(k.replace("_pct", ""), v) for k, v in d7.items() if v is not None]
        if not cands:
            return None
        metric, delta = max(cands, key=lambda kv: kv[1])
    drv = f" - likely driven by your {humanize(pl['likely_driver'])}" if pl.get("likely_driver") else ""
    o = active_offer(m)
    follow = f"a follow-up post that pushes your {o}" if o else "a follow-up post"
    body = (f"{sal}, nice: {humanize(metric)} are up {pct(delta)} over the last {window}{drv}. "
            f"Momentum like this fades fast - want me to draft {follow} while it's hot? Reply YES.")
    return dict(body=body, cta="binary_yes_stop",
                rationale="Positive spike with the real delta and driver; recommends compounding it with one drafted post.",
                detail=f"{humanize(metric)} {delta*100:+.0f}% over {window}{drv}.", action=follow)


def b_seasonal_dip(cat, m, t, c):
    sal = salute(cat, m)
    pl = t["payload"]
    agg = m.get("customer_aggregate", {})
    note = humanize(pl.get("season_note")) if pl.get("season_note") else "seasonal"
    mem = f" You have {agg['total_active_members']} active members - protecting them matters more than chasing new leads right now." if agg.get("total_active_members") else " Protecting repeat customers matters more than chasing new leads right now."
    body = (f"{sal}, {humanize(pl.get('metric', 'views'))} are down {pct(pl.get('delta_pct'))} over {pl.get('window', '7d')} - this matches the usual {note} dip, not a problem with your listing.{mem} "
            f"Want me to draft a win-back note for people who haven't visited in 3+ weeks? Reply YES.")
    return dict(body=body, cta="binary_yes_stop", rationale="Reframes an expected seasonal dip so the merchant doesn't overreact; redirects to retention.",
                detail=f"Expected {note} dip.", action="the win-back note")


def b_milestone(cat, m, t, c):
    sal = salute(cat, m)
    pl = t["payload"]
    if pl.get("value_now") and pl.get("milestone_value"):
        gap = pl["milestone_value"] - pl["value_now"]
        fact = f"you're at {pl['value_now']} {humanize(pl.get('metric', 'reviews')).replace('review count', 'reviews').replace('count', '').strip()}" + (f" - just {gap} away from {pl['milestone_value']}" if gap > 0 else f", crossing {pl['milestone_value']}")
    else:
        n = m.get("customer_aggregate", {}).get("total_unique_ytd")
        if not n:
            return None
        fact = f"you've served {n:,} unique customers this year"
    body = (f"{sal}, milestone: {fact}. A short review request to recent customers is the quickest way to cross it. "
            f"Want me to draft the message? Reply YES.")
    return dict(body=body, cta="binary_yes_stop", rationale="Milestone from the trigger data; simple review-request action.", detail=fact, action="the review-request message")


def b_competitor(cat, m, t, c):
    sal = salute(cat, m)
    pl = t["payload"]
    own = active_offer(m)
    if pl.get("competitor_name"):
        dist = f" {pl['distance_km']} km away" if pl.get("distance_km") else ""
        theirs = f", listing {pl['their_offer']}" if pl.get("their_offer") else ""
        opened = f" (opened {fmt_date(pl['opened_date'])})" if pl.get("opened_date") else ""
        lead = f"{pl['competitor_name']} just opened{dist}{opened}{theirs}."
    else:
        lead = f"a new {SINGULAR.get(cat.get('slug'), 'business')} opened near {m['identity'].get('locality', 'you')}."
    mine = f"Your {own} is already live; " if own else ""
    body = (f"{sal}, heads-up: {lead} {mine}don't match on price - lead with reviews and your {ctr_line(cat, m) or 'track record'}. "
            f"Want me to draft a post that does that? Reply YES.")
    return dict(body=body, cta="binary_yes_stop", rationale="Competitor event from the trigger; advises differentiation rather than a price war and offers a drafted post.",
                detail=lead, action="the differentiation post")


def b_curious(cat, m, t, c):
    sal, slug = salute(cat, m), cat.get("slug")
    tr = trend_for(cat, m)
    ref = f" For reference, searches for '{tr['query']}' are {tr['delta_yoy']*100:+.0f}% YoY." if tr and tr.get("delta_yoy") is not None else ""
    body = (f"{sal}, quick one - {CTA_Q.get(slug, 'what is in highest demand this week?')}{ref} "
            f"Reply with a line and I'll turn it into a post you can publish today.")
    return dict(body=body, cta="open_ended", rationale="Curiosity/asking-the-merchant trigger, with a real category trend as reciprocity.",
                detail="A one-line answer is enough.", action="a ready-to-publish post")


def b_dormant(cat, m, t, c):
    sal = salute(cat, m)
    pl = t["payload"]
    days = pl.get("days_since_last_merchant_message")
    if not days:
        s = has_signal(m, "dormant_with_vera")
        mm = re.search(r"(\d+)d", s or "")
        days = int(mm.group(1)) if mm else None
    gap = f"it's been {days} days - " if days else ""
    body = (f"{sal}, {gap}here's where your listing stands: {perf_line(m)}" + (f" ({ctr_line(cat, m)})" if ctr_line(cat, m) else "") + ". "
            f"Want a 3-point fix list I can action for you? Reply YES.")
    return dict(body=body, cta="binary_yes_stop", rationale="Re-engagement using a fresh snapshot of the merchant's real numbers rather than a generic check-in.",
                detail=perf_line(m), action="the 3-point fix list")


def b_renewal(cat, m, t, c):
    sal = salute(cat, m)
    s = m.get("subscription", {})
    days = s.get("days_remaining")
    body = (f"{sal}, your {s.get('plan', '')} plan has {days} days left. In the last {m['performance'].get('window_days', 30)} days it brought "
            f"{perf_line(m).rsplit(' in ', 1)[0]}. Want me to send the renewal link so there's no gap? Reply YES.")
    return dict(body=body, cta="binary_yes_stop", rationale="Renewal framed around the merchant's actual 30-day results (loss aversion).",
                detail=perf_line(m), action="your renewal link")


def b_gbp(cat, m, t, c):
    sal = salute(cat, m)
    pl = t["payload"]
    up = f"verified profiles see roughly +{pl['estimated_uplift_pct']*100:.0f}% more visibility" if pl.get("estimated_uplift_pct") else "verified profiles get more visibility"
    path = humanize(pl.get("verification_path")).replace("postcard or phone call", "a postcard or phone call")
    body = (f"{sal}, your Google profile is still unverified - {up}. Verification takes {path}. "
            f"Want me to start it now? Reply YES.")
    return dict(body=body, cta="binary_yes_stop", rationale="Unverified GBP with the payload's uplift estimate and the verification path; one-step start.",
                detail=up, action="the verification request")


def b_winback_m(cat, m, t, c):
    sal = salute(cat, m)
    pl = t["payload"]
    bits = []
    if pl.get("days_since_expiry"):
        bits.append(f"your plan expired {pl['days_since_expiry']} days ago")
    if pl.get("perf_dip_pct"):
        bits.append(f"views are down {pct(pl['perf_dip_pct'])}")
    if pl.get("lapsed_customers_added_since_expiry"):
        bits.append(f"{pl['lapsed_customers_added_since_expiry']} more customers have lapsed since")
    lead = ", ".join(bits) if bits else "your plan has lapsed"
    body = f"{sal}, {lead}. That's recoverable. Want me to reactivate and send a win-back message to the lapsed customers? Reply YES."
    return dict(body=body, cta="binary_yes_stop", rationale="Win-back anchored on expiry days, dip and lapsed-customer count from the trigger.",
                detail=lead, action="the reactivation and win-back message")


def b_ipl(cat, m, t, c):
    sal = salute(cat, m)
    pl = t["payload"]
    tm = fmt_time(pl.get("match_time_iso"))
    o = active_offer(m)
    head = f"{pl.get('match', 'IPL match')} at {pl.get('venue', 'the stadium')}" + (f", {tm}" if tm else "") + " today."
    if pl.get("is_weeknight") is False:
        adv = (f"It's a weekend match - people tend to watch at home, so skip a match-night dine-in promo and push delivery" +
               (f" with your {o}" if o else "") + " instead.")
        q = "Want me to draft the delivery banner + story? Reply YES."
    else:
        adv = "Weeknight match - good window for a match-night combo" + (f" built on your {o}" if o else "") + "."
        q = "Want me to draft the promo + story? Reply YES."
    return dict(body=f"{sal}, {head} {adv} {q}", cta="binary_yes_stop",
                rationale="Match details from the trigger + weeknight/weekend judgement; recommends the right play for the day.",
                detail=head + " " + adv, action="the banner and story")


def b_festival(cat, m, t, c):
    sal = salute(cat, m)
    pl = t["payload"]
    o = active_offer(m) or suggest_offer(cat, m)
    if pl.get("festival"):
        when = f" ({fmt_date(pl.get('date'))}, {pl['days_until']} days out)" if pl.get("days_until") else ""
        lead = f"{pl['festival']}{when} is coming"
    else:
        b = (cat.get("seasonal_beats") or [{}])[0]
        lead = f"festive window ahead ({b.get('month_range', '')}: {b.get('note', '')})".replace(" ()", "")
    body = (f"{sal}, {lead}. Early campaigns get the bookings - want me to draft a festive post" +
            (f" around {o}" if o else "") + " and a WhatsApp for your past customers? Reply YES.")
    return dict(body=body, cta="binary_yes_stop", rationale="Festival/seasonal timing with a catalog/live offer; draft-for-you action.", detail=lead, action="the festive post and WhatsApp")


def planning_draft(topic: str, cat: dict, m: dict) -> str:
    tp = (topic or "").lower()
    o = active_offer(m)
    if "thali" in tp or "corporate" in tp:
        return ("Corporate lunch box plan - min 10 thalis/day, order by 10am, delivered 12:30-1pm, billed weekly to the office"
                + (f"; built on your {o}" if o else "") + ". Launch via a Google post + WhatsApp to nearby offices.")
    if "yoga" in tp and "kid" in tp:
        return ("4-week summer batch for ages 6-12, 3 mornings/week, 45-min sessions, small batches with a free parent demo on day 1"
                + (f"; cross-sell with your {o}" if o else "") + ". Launch via a Google post + WhatsApp to current members' families.")
    o2 = suggest_offer(cat, m)
    return (f"A first version of {humanize(topic) or 'your idea'}: a limited-time launch offer" + (f" (e.g. {o2})" if o2 else "") +
            ", one clear start date, and a Google post + WhatsApp to past customers.")


def b_planning(cat, m, t, c):
    sal = salute(cat, m)
    pl = t["payload"]
    topic = pl.get("intent_topic", "")
    draft = planning_draft(topic, cat, m)
    body = (f"{sal}, here's a first draft for {humanize(topic) or 'your plan'}: {draft} "
            f"Reply GO and I'll prepare the posts and publish once you approve.")
    return dict(body=body, cta="binary_yes_stop", rationale="Merchant already asked for this; delivers the draft immediately instead of asking more questions.",
                detail=draft, action="the posts and launch plan", topic=topic)


def b_generic(cat, m, t, c):
    sal = salute(cat, m)
    hints = _dip_hints(cat, m)
    fix = hints[0] if hints else (ctr_line(cat, m) or "")
    body = (f"{sal}, quick look at your listing: {perf_line(m)}" + (f". Worth fixing: {fix}" if fix else "") +
            ". Want me to draft the fix? Reply YES.")
    return dict(body=body, cta="binary_yes_stop", rationale="Fallback: grounded in the merchant's own numbers and strongest fixable signal.", detail=perf_line(m), action="the fix")


# ----------------------------------------------------------------------------
# Customer-facing builders (send_as = merchant_on_behalf)
# ----------------------------------------------------------------------------
def _cust_head(cat, m, c):
    name = c["identity"].get("name", "there")
    return name, m["identity"]["name"], EMOJI.get(cat.get("slug"), "")


def _rel_offer(m, c, extra_words=()):
    words = set(w.lower() for w in (c.get("relationship", {}).get("services_received") or [])) | set(extra_words)
    for title in active_offers(m):
        if any(w and w in title.lower() for w in words):
            return title
    return None


def c_recall(cat, m, t, c):
    name, shop, em = _cust_head(cat, m, c)
    mix = lang_mix(c)
    pl = t["payload"]
    svc = humanize(pl.get("service_due") or SVC_DEFAULT.get(cat.get("slug"), "visit")).replace("6 month", "6-month").replace("3 month", "3-month")
    last = fmt_date(pl.get("last_service_date") or c["relationship"].get("last_visit"))
    slots = [s.get("label") for s in (pl.get("available_slots") or []) if s.get("label")]
    pref = humanize(c.get("preferences", {}).get("preferred_slots"))
    off = _rel_offer(m, c, svc.split())
    if slots:
        sl = (" Apke liye 2 slots ready hain: " if mix else " Two slots are ready: ") + " or ".join(f"{i+1}) {s}" for i, s in enumerate(slots[:2])) + "."
        ask = " Reply 1 ya 2, ya apna time bata dijiye." if mix else " Reply 1 or 2, or tell us a time that works."
    else:
        sl = ""
        ask = (f" {pref.capitalize()} slot rakh dein? Reply YES." if pref else " Reply YES and we'll share slots.") if mix else (f" Shall we hold a {pref} slot? Reply YES." if pref else " Reply YES and we'll share slots.")
    offline = (f" {off} is live." if off else "")
    if mix:
        body = f"Hi {name}, {shop} yahan {em} - aapki {svc} due hai (last visit {last}).{sl}{offline}{ask}"
    else:
        body = f"Hi {name}, {shop} here {em} - your {svc} is due (last visit {last}).{sl}{offline}{ask}"
    return dict(body=body.replace("  ", " "), cta="multi_choice_slot" if slots else "binary_yes_stop",
                rationale="Customer recall with real last-visit date, real slots and language/slot preference honoured.", slots=slots,
                detail=f"{svc}, last visit {last}", action="your slot")


def c_appt(cat, m, t, c):
    name, shop, em = _cust_head(cat, m, c)
    mix = lang_mix(c)
    body = (f"Hi {name}, {shop} se reminder {em} - aapki appointment kal hai. Reply 1 to confirm, 2 to reschedule." if mix
            else f"Hi {name}, reminder from {shop} {em} - your appointment is tomorrow. Reply 1 to confirm, 2 to reschedule.")
    return dict(body=body, cta="multi_choice_slot", rationale="Appointment-tomorrow reminder with a simple confirm/reschedule reply.", detail="appointment tomorrow", action="your confirmation")


def c_lapsed(cat, m, t, c):
    name, shop, em = _cust_head(cat, m, c)
    mix = lang_mix(c)
    pl = t["payload"]
    last = fmt_date(c["relationship"].get("last_visit"))
    days = pl.get("days_since_last_visit")
    gone = f"{days} din" if (mix and days) else (f"{days} days" if days else ("kaafi time" if mix else "a while"))
    focus = f" Aapka {humanize(pl['previous_focus'])} goal yaad hai." if (mix and pl.get("previous_focus")) else (f" We remember your {humanize(pl['previous_focus'])} goal." if pl.get("previous_focus") else "")
    off = active_offer(m)
    offer = f" Abhi {off} chal raha hai." if (mix and off) else (f" Current offer: {off}." if off else "")
    if mix:
        body = f"Hi {name}, {shop} yahan {em} - aapko dekhe {gone} ho gaye (last visit {last}).{focus} Koi pressure nahi!{offer} Reply YES agar slot chahiye."
    else:
        body = f"Hi {name}, {shop} here {em} - it's been {gone} since your last visit ({last}).{focus} No pressure at all.{offer} Reply YES if you'd like a slot held."
    return dict(body=body, cta="binary_yes_stop", rationale="Soft win-back using the real last-visit date, prior goal and live offer; no pressure tone.", detail=f"last visit {last}", action="your slot")


def c_refill(cat, m, t, c):
    name, shop, em = _cust_head(cat, m, c)
    pl = t["payload"]
    mols = pl.get("molecule_list") or []
    runs = fmt_date(pl.get("stock_runs_out_iso"))
    senior = next((o for o in active_offers(m) if "senior" in o.lower()), None)
    deliv = next((o for o in active_offers(m) if "delivery" in o.lower()), None)
    perks = ", ".join(x for x in (senior and f"{senior} applied", deliv and (f"{deliv}" if not pl.get("delivery_address_saved") else f"{deliv} to your saved address")) if x)
    if mols:
        molpart = f"{', '.join(mols).capitalize()} {'khatam hone wali hain' if not runs else 'run out on ' + runs}."
    else:
        molpart = "Aapki regular refill due hai."
    body = (f"Namaste {name} - {shop} yahan {em}. {molpart} Same dose, same brand pack ready hai." + (f" {perks}." if perks else "") +
            " Reply CONFIRM to dispatch, or call us if any dosage has changed.")
    return dict(body=body.replace("  ", " "), cta="binary_yes_stop", rationale="Chronic refill reminder with molecule names, run-out date and real perks; senior-respectful tone.",
                detail=f"{', '.join(mols)} run out {runs}", action="the dispatch")


def c_wedding(cat, m, t, c):
    name, shop, em = _cust_head(cat, m, c)
    mix = lang_mix(c)
    pl = t["payload"]
    prog = humanize(pl.get("next_step_window_open") or "next prep step")
    wd = fmt_date(pl.get("wedding_date"))
    days = f" ({pl['days_to_wedding']} days away)" if pl.get("days_to_wedding") else ""
    body = (f"Hi {name}, {shop} yahan {em} - aapki shaadi {wd}{days}. Ab {prog} start karne ki window khuli hai. Reply YES, hum plan aur slots share karte hain." if mix
            else f"Hi {name}, {shop} here {em} - your wedding is on {wd}{days}, and the {prog} window is open now. Reply YES and we'll share the plan and slots.")
    return dict(body=body, cta="binary_yes_stop", rationale="Wedding follow-up using the real date and next-step window from the trigger.", detail=prog, action="the plan and slots")


def c_trial(cat, m, t, c):
    name, shop, em = _cust_head(cat, m, c)
    mix = lang_mix(c)
    off = active_offer(m)
    last = fmt_date(c["relationship"].get("last_visit"))
    offer = f" {off} available hai." if (mix and off) else (f" {off} is available." if off else "")
    body = (f"Hi {name}, {shop} yahan {em} - aapki trial ({last}) kaisi rahi?{offer} Reply YES agar aage badhna hai, hum sab set kar denge." if mix
            else f"Hi {name}, {shop} here {em} - how did your trial on {last} go?{offer} Reply YES to continue and we'll set everything up.")
    return dict(body=body, cta="binary_yes_stop", rationale="Trial follow-up while it's fresh, referencing the real visit date and live offer.", detail=f"trial {last}", action="your enrolment")


BUILDERS = {
    "research_digest": b_research, "regulation_change": b_regulation, "cde_opportunity": b_cde,
    "category_seasonal": b_seasonal, "supply_alert": b_supply, "perf_dip": b_perf_dip, "perf_spike": b_perf_spike,
    "seasonal_perf_dip": b_seasonal_dip, "milestone_reached": b_milestone, "competitor_opened": b_competitor,
    "curious_ask_due": b_curious, "dormant_with_vera": b_dormant, "renewal_due": b_renewal, "gbp_unverified": b_gbp,
    "winback_eligible": b_winback_m, "ipl_match_today": b_ipl, "festival_upcoming": b_festival,
    "active_planning_intent": b_planning,
}
CUST_BUILDERS = {
    "recall_due": c_recall, "appointment_tomorrow": c_appt, "customer_lapsed_soft": c_lapsed, "customer_lapsed_hard": c_lapsed,
    "chronic_refill_due": c_refill, "wedding_package_followup": c_wedding, "trial_followup": c_trial,
}


def compose(category: dict, merchant: dict, trigger: dict, customer: Optional[dict] = None) -> dict:
    """Deterministic rule-based compose. Returns body, cta, send_as, suppression_key, rationale (+ internals)."""
    kind = trigger.get("kind", "")
    out = None
    try:
        if customer and kind in CUST_BUILDERS:
            out = CUST_BUILDERS[kind](category, merchant, trigger, customer)
        elif kind in BUILDERS:
            out = BUILDERS[kind](category, merchant, trigger, customer)
    except Exception:
        out = None
    if not out:
        out = b_generic(category, merchant, trigger, customer)
    cust_scope = bool(customer) and kind in CUST_BUILDERS
    out["send_as"] = "merchant_on_behalf" if cust_scope else "vera"
    out["suppression_key"] = trigger.get("suppression_key") or f"{kind}:{merchant.get('merchant_id')}"
    out["body"] = re.sub(r"\s+", " ", out["body"]).strip()
    return out


# ----------------------------------------------------------------------------
# Optional LLM polish (validated, falls back to the rule-based draft)
# ----------------------------------------------------------------------------
LLM_SYSTEM = """You are Vera, magicpin's WhatsApp assistant for Indian merchants. Improve the DRAFT into the single best next message.
Hard rules:
- Use ONLY facts, names and numbers present in CONTEXT. Never invent offers, stats, sources, competitors or dates.
- One clear CTA, placed in the last sentence. Binary (reply YES) for actions; none for pure information.
- Lead with the trigger (why now) and one verifiable anchor (number, date, source). Peer/colleague tone, no hype, no long preamble, no re-introduction.
- Match the category voice and avoid its taboo words. Match the language: Hindi-English mix if the merchant/customer uses Hindi.
- Merchant-facing: max ~70 words. Customer-facing: written as the merchant (merchant_on_behalf), max ~55 words, greet by name.
Return ONLY JSON: {"body": "...", "cta": "binary_yes_stop|open_ended|none|multi_choice_slot", "rationale": "one sentence"}"""


def _trim_ctx(cat, m, t, c, draft):
    cat_small = {k: cat.get(k) for k in ("slug", "voice", "peer_stats", "offer_catalog", "digest", "seasonal_beats", "trend_signals")}
    m_small = {k: m.get(k) for k in ("merchant_id", "identity", "subscription", "performance", "offers", "customer_aggregate", "signals", "review_themes")}
    m_small["recent_conversation"] = (m.get("conversation_history") or [])[-3:]
    return {"category": cat_small, "merchant": m_small, "trigger": t, "customer": c, "draft": draft}


def _llm_call(prompt: str) -> Optional[str]:
    try:
        if LLM_PROVIDER == "anthropic":
            body = {"model": LLM_MODEL or "claude-sonnet-5-5", "max_tokens": 600, "temperature": 0, "system": LLM_SYSTEM,
                    "messages": [{"role": "user", "content": prompt}]}
            req = urllib.request.Request("https://api.anthropic.com/v1/messages", json.dumps(body).encode(),
                                         {"content-type": "application/json", "x-api-key": LLM_KEY, "anthropic-version": "2023-06-01"})
            with urllib.request.urlopen(req, timeout=LLM_BUDGET_S) as r:
                return json.loads(r.read())["content"][0]["text"]
        body = {"model": LLM_MODEL or "gpt-4o-mini", "temperature": 0, "max_tokens": 600,
                "messages": [{"role": "system", "content": LLM_SYSTEM}, {"role": "user", "content": prompt}]}
        req = urllib.request.Request(LLM_BASE_URL, json.dumps(body).encode(),
                                     {"content-type": "application/json", "authorization": f"Bearer {LLM_KEY}"})
        with urllib.request.urlopen(req, timeout=LLM_BUDGET_S) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]
    except Exception:
        return None


def _num_universe(obj) -> set:
    s = set()
    blob = json.dumps(obj, ensure_ascii=False)
    for x in re.findall(r"\d[\d,]*\.?\d*", blob):
        s.add(x.replace(",", "").rstrip("."))

    def walk(o):
        if isinstance(o, float):
            s.add(f"{o * 100:.0f}"); s.add(f"{o * 100:.1f}")
        elif isinstance(o, dict):
            [walk(v) for v in o.values()]
        elif isinstance(o, list):
            [walk(v) for v in o]
    walk(obj)
    return s


def _valid(llm: dict, cat: dict, universe: set) -> bool:
    b = llm.get("body")
    if not isinstance(b, str) or not (25 <= len(b) <= 800):
        return False
    low = b.lower()
    for w in (cat.get("voice", {}).get("vocab_taboo") or []):
        if w.lower().split(" (")[0] in low:
            return False
    for x in re.findall(r"\d[\d,]*\.?\d*", b):
        if x.replace(",", "").rstrip(".") not in universe:
            return False
    return True


def llm_improve(cat, m, t, c, draft: dict) -> Optional[dict]:
    ctx = _trim_ctx(cat, m, t, c, draft["body"])
    prompt = "CONTEXT:\n" + json.dumps(ctx, ensure_ascii=False)
    key = hashlib.sha256(prompt.encode()).hexdigest()
    if key in LLM_CACHE:
        return LLM_CACHE[key]
    raw = _llm_call(prompt)
    res = None
    if raw:
        try:
            j = json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip())
            if _valid(j, cat, _num_universe(ctx)):
                res = {"body": re.sub(r"\s+", " ", j["body"]).strip(), "cta": j.get("cta") or draft["cta"],
                       "rationale": j.get("rationale") or draft["rationale"]}
        except Exception:
            res = None
    LLM_CACHE[key] = res
    return res


# ----------------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------------
def counts() -> dict:
    with LOCK:
        return {s: len(CTX[s]) for s in SCOPES}


@app.get("/v1/healthz")
async def healthz():
    return {"status": "ok", "uptime_seconds": int(time.time() - START), "contexts_loaded": counts()}


@app.get("/v1/metadata")
async def metadata():
    return {"team_name": os.getenv("TEAM_NAME", "Team Vera"), "team_members": [os.getenv("TEAM_MEMBER", "Aditya Yadav")],
            "model": (LLM_MODEL or "claude-sonnet-5-5") + " (optional polish) + rule-based composer" if LLM_KEY else "rule-based composer (deterministic)",
            "approach": "trigger-kind router over grounded templates; optional validated LLM polish; stateful reply handler with auto-reply/intent/hostility detection",
            "contact_email": os.getenv("CONTACT_EMAIL", "you@example.com"), "version": "1.0.0",
            "submitted_at": os.getenv("SUBMITTED_AT", datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"))}


@app.post("/v1/context")
async def push_context(request: Request):
    try:
        b = await request.json()
        scope, cid, ver, payload = b["scope"], b["context_id"], int(b["version"]), b["payload"]
    except Exception as e:
        return JSONResponse({"accepted": False, "reason": "malformed", "details": str(e)}, status_code=400)
    if scope not in SCOPES:
        return JSONResponse({"accepted": False, "reason": "invalid_scope", "details": f"scope must be one of {SCOPES}"}, status_code=400)
    with LOCK:
        cur = CTX[scope].get(cid)
        if cur and cur["version"] > ver:
            return JSONResponse({"accepted": False, "reason": "stale_version", "current_version": cur["version"]}, status_code=409)
        if not (cur and cur["version"] == ver):
            CTX[scope][cid] = {"version": ver, "payload": payload}
    return {"accepted": True, "ack_id": f"ack_{cid}_v{ver}", "stored_at": datetime.utcnow().isoformat() + "Z"}


def _tid(x) -> Optional[str]:
    return x.get("id") if isinstance(x, dict) else x


@app.post("/v1/tick")
async def tick(request: Request):
    try:
        b = await request.json()
    except Exception:
        return {"actions": []}
    tids = [_tid(x) for x in (b.get("available_triggers") or [])]
    cands = []
    with LOCK:
        for tid in tids:
            t = get_ctx("trigger", tid)
            if not t:
                continue
            mid = t.get("merchant_id") or (t.get("payload") or {}).get("merchant_id")
            cid = t.get("customer_id") or (t.get("payload") or {}).get("customer_id")
            m = get_ctx("merchant", mid)
            if not m:
                continue
            cat = get_ctx("category", m.get("category_slug"))
            if not cat:
                continue
            conv_id = f"conv_{mid}_{tid}"
            sk = t.get("suppression_key") or f"{t.get('kind')}:{mid}"
            if conv_id in CONV or sk in USED_KEYS:
                continue
            cust = get_ctx("customer", cid) if cid else None
            if t.get("scope") == "customer" or cid:
                if not cust:
                    continue
                if cust.get("preferences", {}).get("reminder_opt_in") is False:
                    continue
            cands.append((t.get("urgency", 1), tid, t, m, cat, cust, conv_id, sk))
    cands.sort(key=lambda x: (-x[0], x[1]))

    chosen, seen_m = [], set()
    for urg, tid, t, m, cat, cust, conv_id, sk in cands:
        if m["merchant_id"] in seen_m:
            continue
        seen_m.add(m["merchant_id"])
        chosen.append((tid, t, m, cat, cust, conv_id, sk))
        if len(chosen) >= 20:
            break

    drafts = [(x, compose(x[3], x[2], x[1], x[4])) for x in chosen]
    finals = {x[0]: d for x, d in drafts}
    if LLM_KEY and drafts:
        pool = ThreadPoolExecutor(max_workers=8)
        futs = {pool.submit(llm_improve, x[3], x[2], x[1], x[4], d): x[0] for x, d in drafts}
        done, _ = wait(list(futs), timeout=LLM_BUDGET_S + 1)
        for f in done:
            try:
                r = f.result()
                if r:
                    finals[futs[f]].update(r)
            except Exception:
                pass
        pool.shutdown(wait=False)

    actions = []
    for (tid, t, m, cat, cust, conv_id, sk), _ in drafts:
        d = finals[tid]
        with LOCK:
            USED_KEYS.add(sk)
            if d.get("digest"):
                USED_DIGEST.setdefault(m["merchant_id"], set()).add(d["digest"])
            CONV[conv_id] = {"merchant_id": m["merchant_id"], "customer_id": cust.get("customer_id") if cust else None,
                             "kind": t.get("kind"), "sent": [d["body"]], "turns": 0, "detail": d.get("detail", ""),
                             "action": d.get("action", "the next step"), "topic": d.get("topic"), "slots": d.get("slots") or [],
                             "ended": False, "category": cat.get("slug")}
        name = (cust or {}).get("identity", {}).get("name") if cust else salute(cat, m)
        actions.append({
            "conversation_id": conv_id, "merchant_id": m["merchant_id"], "customer_id": cust.get("customer_id") if cust else None,
            "send_as": d["send_as"], "trigger_id": tid, "template_name": f"vera_{t.get('kind', 'generic')}_v1",
            "template_params": [name or "", humanize(t.get("kind")), d["body"][:80]],
            "body": d["body"], "cta": d["cta"], "suppression_key": sk, "rationale": d["rationale"]})
    return {"actions": actions}


# ----------------------------------------------------------------------------
# Reply handling
# ----------------------------------------------------------------------------
AUTO = [r"thank(s| you) for (contacting|reaching|your message|messaging)", r"our team will (respond|get back|reach|contact)",
        r"automated (assistant|message|reply|response)", r"auto[- ]?reply", r"aapki jaankari ke liye", r"hamari team tak",
        r"will get back to you", r"out of (the )?office", r"currently (unavailable|away|closed)", r"main ek automated",
        r"we (will|shall) (contact|respond|revert)", r"this is an automated", r"business hours", r"we are (currently )?closed"]
STOP = [r"\bstop\b", r"spam", r"useless", r"don'?t (message|text|call|contact|send)", r"do not (message|contact|text|send)",
        r"leave me alone", r"unsubscribe", r"not interested", r"nahi chahiye", r"mat bhejo", r"band karo", r"\bno thanks?\b", r"remove me"]
ABUSE = [r"idiot", r"stupid", r"shut up", r"fuck", r"bloody", r"nonsense", r"rubbish", r"waste of"]
OFFTOPIC = [r"\bgst\b", r"\bitr\b", r"income tax", r"\btax(es)?\b", r"\bloan\b", r"insurance", r"\blawyer\b", r"\bsalary\b", r"\bjoke\b",
            r"\brecipe\b", r"weather", r"cricket score", r"\bvisa\b", r"\bpassport\b", r"\bresume\b", r"legal notice"]
LATER = [r"\b(later|busy|tomorrow|next week|baad mein|abhi nahi|not now|call me later|in a meeting)\b"]
INTENT = [r"\b(yes|yeah|yep|yup|sure|ok(ay)?|haan|han|ha|bilkul|theek hai|done)\b", r"let'?s (do|go|start|proceed)", r"go ahead", r"do it",
          r"kar do", r"\bkaro\b", r"send (it|me|the|over)", r"please (send|do|proceed|share)", r"i want to (join|start|try|sign)", r"sign me up",
          r"what'?s next", r"whats next", r"proceed", r"confirm", r"chalega", r"\bbhej", r"\bjoin\b", r"judna", r"\bgo\b"]
QUESTION = [r"\?", r"^(how|what|why|when|where|which|kya|kitna|kaise|kab|kyun|can you|could you)\b", r"tell me more", r"details", r"more info"]


def _any(pats, s):
    return any(re.search(p, s) for p in pats)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9\u0900-\u097f ]+", " ", (s or "").lower()).strip()


def _sal_for(conv, m_id):
    m = get_ctx("merchant", m_id)
    cat = get_ctx("category", (m or {}).get("category_slug"))
    return salute(cat or {}, m) if m else "there"


def _fresh(conv, body):
    """Never send the same body twice in a conversation."""
    if body in conv["sent"]:
        body = body.rstrip(".! ") + " (sharing this again in case it got buried)."
        if body in conv["sent"]:
            return None
    conv["sent"].append(body)
    return body


@app.post("/v1/reply")
async def reply(request: Request):
    try:
        b = await request.json()
        cid = b["conversation_id"]
        msg = (b.get("message") or "").strip()
    except Exception:
        return JSONResponse({"action": "wait", "wait_seconds": 600, "rationale": "malformed request"})
    mid = b.get("merchant_id")
    role = b.get("from_role", "merchant")
    turn = int(b.get("turn_number") or 1)
    with LOCK:
        conv = CONV.setdefault(cid, {"merchant_id": mid, "customer_id": b.get("customer_id"), "kind": "generic", "sent": [], "turns": 0,
                                     "detail": "", "action": "the draft", "topic": None, "slots": [], "ended": False, "category": None})
        conv["turns"] += 1
        mid = mid or conv.get("merchant_id")
        n = _norm(msg)
        sal = _sal_for(conv, mid)

        def end(body, why):
            conv["ended"] = True
            return {"action": "end", "body": body, "rationale": why}

        if conv["ended"]:
            return {"action": "end", "rationale": "Conversation already closed."}
        if not n:
            return {"action": "wait", "wait_seconds": 900, "rationale": "Empty message; waiting."}

        if role == "customer":
            return _customer_reply(conv, n, msg)

        # 1. auto-reply detection (per conversation AND per merchant, since judges may rotate conversation ids)
        auto_key = f"{mid}|{n}"
        AUTO_SEEN[auto_key] = AUTO_SEEN.get(auto_key, 0) + 1
        prev = [x for x in conv.get("merchant_msgs", [])]
        conv.setdefault("merchant_msgs", []).append(n)
        is_auto = _any(AUTO, n) or n in prev or AUTO_SEEN[auto_key] >= 2
        if is_auto:
            conv["auto"] = conv.get("auto", 0) + 1
            if conv["auto"] >= 2 or AUTO_SEEN[auto_key] >= 2:
                return end("", "Same canned auto-reply repeated; exiting gracefully instead of burning turns.")
            body = _fresh(conv, f"Looks like an auto-reply - no problem. {sal}, when the owner is free, just reply YES and I'll send the details here.")
            return {"action": "send", "body": body, "cta": "binary_yes_stop", "rationale": "Auto-reply detected; one owner-directed nudge, then stop."}

        # 2. explicit stop / not interested
        if _any(STOP, n):
            return end(f"Sorry for the interruption, {sal} - I won't message again. If you ever want help with your listing, just say hi.",
                       "Merchant asked to stop / not interested; exiting politely.")
        # 3. abuse without a stop request: apologise once, stay professional
        if _any(ABUSE, n):
            body = _fresh(conv, f"Sorry about the frustration, {sal}. I'll keep it short: I can help with your listing and offers, nothing else. Reply YES if you'd like that, or STOP and I won't message again.")
            return {"action": "send", "body": body or "Sorry about that.", "cta": "binary_yes_stop", "rationale": "Hostile tone; apologise, stay on-mission, offer opt-out."}
        # 4. off-topic
        if _any(OFFTOPIC, n):
            body = _fresh(conv, f"That's outside what I can help with here, {sal} - a CA or specialist is the right call. On your listing, I have {conv['action']} ready whenever you say YES.")
            return {"action": "send", "body": body, "cta": "binary_yes_stop", "rationale": "Off-topic ask; declined politely and steered back to the original thread."}
        # 5. later / busy
        if _any(LATER, n) and not _any([r"\b(yes|ok|sure|go ahead|let'?s)\b"], n):
            return {"action": "wait", "wait_seconds": 14400, "rationale": "Merchant asked for time; backing off 4 hours."}
        # 6. commitment / intent -> action mode
        if _any(INTENT, n):
            act = conv.get("action") or "the draft"
            body = _fresh(conv, f"Done, {sal} - sending {act} here in a few minutes. Next step: reply CONFIRM once you've checked it and I'll proceed.")
            if not body:
                return {"action": "wait", "wait_seconds": 1800, "rationale": "Already confirmed; waiting for merchant to review."}
            return {"action": "send", "body": body, "cta": "binary_yes_stop", "rationale": "Merchant committed; switched from pitch to action immediately with a concrete next step."}
        # 7. question / info request
        if _any(QUESTION, n) or "?" in msg:
            det = shorten(conv.get("detail") or "", 220)
            det = det if det.endswith((".", "!", "?")) else (det + "." if det else "nothing goes live without your OK.")
            body = _fresh(conv, f"Sure {sal} - {det} Next: say YES and I'll send {conv['action']} here.")
            if not body:
                return end("", "Question already answered; nothing new to add.")
            return {"action": "send", "body": body, "cta": "binary_yes_stop", "rationale": "Answered from the original context, then one clear next step."}
        # 8. default
        if conv["turns"] >= 4 or turn >= 5:
            return end("", "Conversation has run its course without a clear ask; closing gracefully.")
        body = _fresh(conv, f"Got it, {sal}. Say YES and I'll send {conv['action']} here, or tell me what to change first.")
        if not body:
            return end("", "Nothing new to add.")
        return {"action": "send", "body": body, "cta": "binary_yes_stop", "rationale": "Acknowledged and offered the single next step."}


def _customer_reply(conv, n, msg):
    m = get_ctx("merchant", conv.get("merchant_id"))
    shop = m["identity"]["name"] if m else "us"
    if _any(STOP, n):
        conv["ended"] = True
        return {"action": "end", "body": f"No problem - sorry for the bother. We won't message again. - {shop}", "rationale": "Customer opted out."}
    slots = conv.get("slots") or []
    mm = re.match(r"^\s*([12])\b", n)
    if mm and len(slots) >= int(mm.group(1)):
        s = slots[int(mm.group(1)) - 1]
        body = _fresh(conv, f"Done - {s} is booked at {shop}. We'll send a reminder the day before. See you then!")
        return {"action": "send", "body": body or "Booked.", "cta": "none", "rationale": "Customer picked a slot; confirmed it."}
    if _any(INTENT, n):
        body = _fresh(conv, f"Great, confirming now. Reply with the day and time that suits you best and we'll lock it in at {shop}.")
        return {"action": "send", "body": body or "Confirmed.", "cta": "open_ended", "rationale": "Customer said yes; moved to booking."}
    offers = active_offers(m) if m else []
    info = f" Current offer: {offers[0]}." if offers else ""
    body = _fresh(conv, f"Happy to help.{info} Tell us a day and time and we'll book it at {shop}.")
    if not body:
        conv["ended"] = True
        return {"action": "end", "rationale": "Nothing new to add."}
    return {"action": "send", "body": body, "cta": "open_ended", "rationale": "Answered briefly and asked for a preferred time."}


@app.post("/v1/teardown")
async def teardown():
    with LOCK:
        for s in SCOPES:
            CTX[s].clear()
        CONV.clear(); USED_KEYS.clear(); USED_DIGEST.clear(); AUTO_SEEN.clear(); LLM_CACHE.clear()
    return {"ok": True}
