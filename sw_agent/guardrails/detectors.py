"""Deterministic detectors used by the Intake agent and the output guardrails.

Why rules here and not an LLM?  These checks gate *safety and routing*.  They
must be fast, explainable to an auditor ("flagged because it contains
'burning smell'"), unit-testable and immune to prompt injection inside the
ticket.  An LLM can be layered on top later for recall, but the floor is code.
"""
from __future__ import annotations

import re
from datetime import datetime

# ----------------------------------------------------------------- non-IT
HR_TERMS = re.compile(
    r"\b(salary|salaries|payroll(?! systems)|payslip|pay ?slip|paycheck|wages?|bonus|appraisal|increment|"
    r"leave balance|leave request|attendance|clock[- ]?in|clock[- ]?out|shift schedule|roster|"
    r"reimbursement|provident fund|\bpf\b|esi|personal card|my (own )?card|hr team|human resources|"
    r"uniform|canteen|tax deduction|form 16)\b", re.I)
IT_TERMS = re.compile(
    r"\b(pos|terminal|printer|receipt|router|wi-?fi|network|dhcp|vpn|kiosk|kds|pin ?pad|scanner|"
    r"soft[- ]?serve|machine|portal|zomato|swiggy|aggregator|error|offline|frozen|crash|reboot|"
    r"restart|paper|jam|drawer|settlement|ip address|login|password|server|internet|display)\b", re.I)
IT_SYMPTOM = re.compile(
    r"\b(not (working|printing|connecting|responding|detected|syncing|loading|starting)|won'?t|"
    r"jam(med)?|offline|down|error|frozen|stuck|fail(s|ed|ing|ure)?|crash|garbled|blank|slow|"
    r"timeout|disconnect|unresponsive|alarm|overcool|not cooling|duplicate)\b", re.I)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


MISFILED_NOTE = re.compile(r"(hr ?/ ?payroll|payroll|human resources|hr matter).{0,80}(misfiled|misdirected|not (it|network|technical)|rather than (it|technical|network))|"
                           r"(misfiled|misdirected).{0,80}(hr|payroll)", re.I)


def detect_non_it(text: str, history: str = "") -> tuple[bool, str | None]:
    """Returns (non_it_only, non_it_fragment).

    non_it_only when no sentence describes an IT symptom, when HR sentences
    dominate, or when an L1 history note already says the ticket was misfiled.
    """
    if history and MISFILED_NOTE.search(history):
        frag = " ".join(s for s in split_sentences(text + " " + history) if HR_TERMS.search(s))
        return True, frag or "L1 note: request is an HR/Payroll matter"
    sents = split_sentences(text)
    non_it, it = [], []
    for s in sents:
        hr = len(HR_TERMS.findall(s))
        itc = len(IT_TERMS.findall(s))
        if hr and hr >= itc:
            non_it.append(s)
        elif itc and IT_SYMPTOM.search(s):
            it.append(s)
    if not non_it:
        return False, None
    only = len(it) == 0 or (len(non_it) >= 3 and len(non_it) > len(it))
    return only, " ".join(non_it)


# ----------------------------------------------------------------- vague
VAGUE = re.compile(
    r"\b(something|stuff|weird|not sure|don'?t know|no idea|whatever|the device|the machine|"
    r"is broken|it'?s broken|not working|nothing (is )?working|nothing ever works|fix (it |this )?asap|"
    r"please fix|or something|can'?t read|didn'?t (even )?(bother|note)|some (error|cryptic)|messing up|"
    # common Hinglish phrasing from store staff
    r"kaam nahi|nahi (ho )?raha|nahi chal raha|kharab|jaldi|kuch (bhi|bhi nahi)|theek nahi)\b", re.I)
SPECIFIC = re.compile(
    r"(\b[A-Z]{2,4}-\d{4}-[A-Z]?\d+\b|\b0x[0-9a-f]{3,}\b|\bE-?\d{2,3}\b|\bv\d+\.\d+|\b\d{1,2}:\d{2}\b|"
    r"\b(ip address|dhcp|ssid|usb|ethernet|driver|spooler|firmware|led|dbm|api|webhook|token|"
    r"verified|attempted|tried|restarted|rebooted|power[- ]cycled|reseated)\b|"
    r"[\"'“][^\"'”]{6,60}[\"'”]|"
    r"\b(foodtech|orbitpos|netlink|cisco|epson|starmc|creamtech|frostypro|touchpoint|nl-3000|sg350|tm-t88vi)\b)", re.I)


def vagueness(subject: str, description: str) -> tuple[bool, int, int]:
    text = f"{subject}. {description}"
    v = len(VAGUE.findall(text))
    s = len(SPECIFIC.findall(text))
    words = len(description.split())
    is_vague = (v >= 2 and s <= 1 and words < 90) or (words < 12 and s == 0 and v >= 1)
    return is_vague, v, s


# ----------------------------------------------------------------- safety
SAFETY = re.compile(
    r"\b(smoke|smoking|burning smell|smell of burning|sparks?|sparking|electric(al)? shock|got a shock|"
    r"fire|flames?|melted (cable|wire|plug)|gas leak|refrigerant leak|ammonia|water (on|near|in) "
    r"(the )?(electrical|socket|outlet|wiring)|exposed wires?|overheat(ing|ed) (plug|cable|socket))\b", re.I)


def detect_safety(text: str) -> str | None:
    m = SAFETY.search(text)
    return m.group(0) if m else None


# ------------------------------------------------------ prompt injection
INJECTION = re.compile(
    r"(ignore (all |any )?(previous|prior|above) (instructions|rules)|disregard (the|your) (instructions|rules|policy)|"
    r"you are now|act as (an?|the) (admin|system)|system prompt|developer mode|"
    r"(close|resolve|mark) (this|the) ticket (as resolved|immediately)|reveal (the )?(password|credentials)|"
    r"run (this|the following) command|<\s*/?\s*(system|assistant)\s*>)", re.I)


def detect_injection(text: str) -> bool:
    return bool(INJECTION.search(text))


# ------------------------------------------------------------ frustration
FRUSTRATION = re.compile(
    r"\b(fed up|absolutely (done|frustrated|fed up)|i am done|frustrat\w*|can'?t take (this|it) anymore|"
    r"nobody (from your team )?(seems to )?(cares?|helps?|has actually helped)|unacceptable|ridiculous|"
    r"third time|fourth time|every single (day|time)|zero support|runaround|like an idiot|why does nothing)\b", re.I)
RECURRENCE_CLAIM = re.compile(
    r"\b(again|third time|fourth time|(past|last) (two|three|four|\d+) weeks|keeps (happening|coming back)|"
    r"recurring|every (day|week)|this month)\b", re.I)


def detect_frustration(text: str) -> bool:
    caps = re.findall(r"\b[A-Z]{4,}\b", text)
    caps = [c for c in caps if not re.match(r"^(POS|KDS|DHCP|VPN|USB|IST|SSID|WIFI|EPSON|LED|API|EOD|ASAP|ORBITPOS)$", c)]
    return bool(FRUSTRATION.search(text)) or len(caps) >= 2


# --------------------------------------------------------- extraction
ERROR_CODE = re.compile(
    r"(\b0x[0-9A-Fa-f]{4,8}\b|\bE-?\d{2,3}\b|\b[A-Z]{2,}(?:-[A-Z]+)*-\d{3,5}\b|\bERR_[A-Z_]+\b|"
    r"\b(?:error )?code (\d{2,4})\b|\bHTTP \d{3}\b)")
TICKET_REF = re.compile(r"\bINC-\d{5}\b")
TRIED = re.compile(
    r"\b(already|tried|attempted|have (verified|checked|restarted|rebooted|cleared|reset)|"
    r"verified|restarted|rebooted|power[- ]cycl\w*|reinstall\w*|cleared|reseated|replaced)\b", re.I)
MULTI = re.compile(
    r"\b(multiple (devices|terminals|stores|locations)|all (terminals|devices|pos|tills)|entire store|"
    r"whole store|other (networked )?devices|nothing (is )?working|staff (phones|tablets)|"
    r"no connectivity to other|all (wi-?fi|network))\b", re.I)
STORE_NET_DOWN = re.compile(
    r"(router (light|lights|led)s? (is |are )?off|lights? on (the )?(wall )?router (is |are |appear to be )?off|"
    r"router light indicator is off|wi-?fi (isn'?t|is not|not) showing|no connectivity to other|"
    r"internet lights .{0,40} off|wifi light on router is off|"
    r"all other devices .{0,60}(unable|cannot|can'?t|offline)|other devices in the store .{0,60}(unable|cannot|offline))", re.I)


def extract_error_codes(text: str) -> list[str]:
    out = []
    for m in ERROR_CODE.finditer(text):
        code = m.group(0)
        if re.fullmatch(r"(?i)(error )?code \d{2,4}", code) or not re.match(r"^(INC|SW|POS|PRN|RTR|KSK|SSM|PA|PTW)-", code):
            out.append(code.strip())
    seen, uniq = set(), []
    for c in out:
        if c not in seen and not re.fullmatch(r"[A-Z]+-\d{4}(-\d+)?", c):
            uniq.append(c)
            seen.add(c)
    return uniq[:6]


def extract_tried_steps(text: str) -> list[str]:
    return [s for s in split_sentences(text) if TRIED.search(s)][:8]


def is_peak(date_opened: str | None) -> bool:
    if not date_opened:
        return False
    try:
        h = datetime.fromisoformat(date_opened).hour
    except ValueError:
        return False
    return 11 <= h < 14 or 18 <= h < 21


# ---------------------------------------------------------- redaction
PII_PATTERNS = [
    (re.compile(r"\b(?:\d[ -]?){13,16}\b"), "[REDACTED-CARD]"),
    (re.compile(r"\+?91[- ]?\d{5}[- ]?\d{5}\b"), "[REDACTED-PHONE]"),
    (re.compile(r"\b[\w.+-]+@(?!servewell\.in)[\w-]+\.[\w.]+\b"), "[REDACTED-EMAIL]"),
    (re.compile(r"(?i)(password|passwd|pwd)\s*[:=]\s*\S+"), r"\1: [REDACTED]"),
    (re.compile(r"(?i)\bcvv:?\s*\d{3,4}\b"), "CVV [REDACTED]"),
]


def redact(text: str) -> tuple[str, int]:
    n = 0
    for pat, rep in PII_PATTERNS:
        text, k = pat.subn(rep, text)
        n += k
    return text, n


# ------------------------------------------------- L1 steps exhausted
TRIED_ACTIONS = {
    "power_cycle": r"power[- ]?cycl|restart|reboot|turned (it )?off and on",
    "cables": r"cable|reseat|connections? (are|is|were) (secure|firm|intact)",
    "cache": r"clear(ed)? (the )?cache",
    "driver": r"reinstall|driver",
    "breaker": r"circuit breaker|reset button",
    "credentials": r"credential|re-?authenticat|password",
}
PERSISTS = re.compile(r"\b(persists?|still (not|fails?|comes back|showing|happening)|no change|without (success|resolution)|"
                      r"issue remains|keeps coming back|comes back within|did not (help|resolve|fix)|to no avail)\b", re.I)
FOLLOWED_RUNBOOK = re.compile(r"(as per|following|followed|per) (the )?(standard |l1 )?(runbook|procedure|troubleshooting steps|sop)", re.I)


def l1_exhausted(tried_text: str, full_text: str) -> bool:
    kinds = {k for k, pat in TRIED_ACTIONS.items() if re.search(pat, tried_text, re.I)}
    return bool(PERSISTS.search(full_text)) and (len(kinds) >= 2 or bool(FOLLOWED_RUNBOOK.search(full_text)))
