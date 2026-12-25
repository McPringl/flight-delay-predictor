"""
A rule-based chatbot for flight-delay questions.

It is a conversation, not a form:
  * you can say things in any order ("delta from atlanta to LA tomorrow at 9am"),
  * it remembers the flight from one message to the next,
  * it asks for whatever is still missing,
  * once it knows the flight it gives the answer, and you can follow up:
    "what if it leaves 2 hours later?", "try friday", "why?", "start over".

No external AI service is used: the understanding is done with patterns,
so it handles common phrasing well but not every possible sentence.
"""

import re
from datetime import date, datetime, time, timedelta
from typing import Callable

# ----------------------------------------------------------------------------
# Vocabulary: city names, airline names, months, weekdays
# ----------------------------------------------------------------------------
CITY_TO_AIRPORT = {
    "atlanta": "ATL", "los angeles": "LAX", "new york": "JFK", "newark": "EWR",
    "laguardia": "LGA", "la guardia": "LGA", "chicago": "ORD", "midway": "MDW",
    "dallas": "DFW", "houston": "IAH", "denver": "DEN", "san francisco": "SFO",
    "seattle": "SEA", "miami": "MIA", "boston": "BOS", "las vegas": "LAS",
    "phoenix": "PHX", "orlando": "MCO", "washington": "DCA", "dulles": "IAD",
    "minneapolis": "MSP", "detroit": "DTW", "philadelphia": "PHL", "charlotte": "CLT",
    "san diego": "SAN", "san antonio": "SAT", "san juan": "SJU",
    "portland": "PDX", "salt lake": "SLC", "nashville": "BNA",
    "austin": "AUS", "tampa": "TPA", "honolulu": "HNL", "san jose": "SJC",
    "new orleans": "MSY", "kansas city": "MCI", "st louis": "STL", "saint louis": "STL",
    "pittsburgh": "PIT", "raleigh": "RDU", "baltimore": "BWI", "fort lauderdale": "FLL",
    "oakland": "OAK", "orange county": "SNA", "indianapolis": "IND", "sacramento": "SMF",
    "anchorage": "ANC", "cleveland": "CLE", "cincinnati": "CVG", "columbus": "CMH",
    "milwaukee": "MKE", "memphis": "MEM", "buffalo": "BUF", "omaha": "OMA", "albuquerque": "ABQ",
    "jacksonville": "JAX", "fort myers": "RSW", "el paso": "ELP", "boise": "BOI", "tucson": "TUS",
    "tulsa": "TUL", "oklahoma city": "OKC", "louisville": "SDF", "hartford": "BDL", "reno": "RNO",
    "love field": "DAL", "hobby": "HOU",
}

# Other airports of a city: "Chicago Midway" is one place (MDW), not ORD and MDW.
OTHER_AIRPORTS = {
    "ORD": {"MDW"}, "DCA": {"IAD", "BWI"}, "JFK": {"LGA", "EWR"}, "IAH": {"HOU"}, "DFW": {"DAL"},
    "LAX": {"BUR", "ONT", "SNA"}, "SFO": {"OAK", "SJC"},
}

# Airline names people actually say -> code.
AIRLINE_WORDS = {
    "american": "AA", "delta": "DL", "united": "UA", "southwest": "WN",
    "alaska": "AS", "jetblue": "B6", "jet blue": "B6", "spirit": "NK",
    "frontier": "F9", "hawaiian": "HA", "allegiant": "G4", "envoy": "MQ",
    "skywest": "OO", "republic": "YX", "mesa": "YV", "psa": "OH",
    "endeavor": "9E", "expressjet": "EV",
}

MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10, "october": 10,
    "nov": 11, "november": 11, "dec": 12, "december": 12,
}
# Monday first, short names too: "fri", "tues".
WEEKDAY_PATTERNS = ["mon(?:day)?", "tue(?:s|sday)?", "wed(?:s|nesday)?", "thu(?:r|rs|rsday)?",
                    "fri(?:day)?", "sat(?:urday)?", "sun(?:day)?"]
MONTH_PATTERN = "|".join(sorted(MONTHS, key=len, reverse=True))

# Airport codes that are also everyday words. They only count as airports in capitals.
WORD_CODES = {"act", "bet", "bro", "day", "dec", "ear", "elm", "far", "fat", "hob", "jan", "law", "lit",
              "mob", "pie", "pit", "pub", "rap", "row", "san", "sat", "sit", "sun", "usa"}
# Words that can follow "from" or "to" without being a place ("to fly", "to 9 am", "to the ...").
NOT_A_PLACE = {"a", "an", "and", "arrive", "ask", "at", "be", "book", "by", "catch", "change", "check", "depart",
               "do", "find", "fly", "get", "go", "have", "here", "home", "in", "it", "know", "leave", "me",
               "make", "midnight", "morning", "afternoon", "evening", "tonight", "my", "next", "noon", "on",
               "see", "take", "that", "the", "there", "this", "today", "tomorrow", "travel", "try", "use",
               "visit", "from", "to", "is", "will", "with", "late", "arriving", "leaving", "departing",
               "around", "flight", "for", "what", "if", "or", "i", "airline", "airlines", "am", "pm",
               "yes", "no", "ok", "okay", "thanks", "day", "later", "earlier", "instead"}

MIN_DATE = date(2023, 1, 1)
MAX_DATE = date(2030, 12, 31)


# ----------------------------------------------------------------------------
# 1. Understanding one message
# ----------------------------------------------------------------------------
def find_airline(text: str, carriers: list[str]) -> str | None:
    lower = text.lower()
    for word, code in AIRLINE_WORDS.items():
        if code in carriers and re.search(r"\b" + re.escape(word) + r"\b", lower):
            return code
    # Codes such as "AA" or "9E": only when written in capitals, so "as" or "mesa" in normal text are ignored.
    for token in re.findall(r"\b[A-Z0-9]{2}\b", text):
        if token in carriers:
            return token
    return None


def find_flight_number(text: str, carriers: list[str]) -> tuple[int | None, str | None]:
    """Return (flight number, carrier code if it was written next to the number)."""
    m = re.search(r"\b([A-Z0-9]{2})\s?(\d{1,4})\b", text)
    if m and m.group(1) in carriers:
        return int(m.group(2)), m.group(1)
    m = re.search(r"\b(?:flight|fl)\s*#?\s*(\d{1,4})\b", text, re.IGNORECASE)
    if m:
        return int(m.group(1)), None
    return None, None


def _is_weekday_not_airport(text: str, m: re.Match) -> bool:
    """SAT and SUN are airports in "to SAT" or "SAT to LAX", and weekdays everywhere else."""
    if m.group(0).upper() not in ("SAT", "SUN"):
        return False
    beside_keyword = (re.search(r"\b(from|to)\s+$", text[:m.start()], re.IGNORECASE)
                      or re.match(r"\s+to\b", text[m.end():], re.IGNORECASE))
    return not (m.group(0).isupper() and beside_keyword)


def _merge_city_and_airport(text: str, found: list[tuple[int, str]],
                            city_spans: list[tuple[int, int]]) -> list[tuple[int, str]]:
    """Turn "Chicago Midway" (or "Midway, Chicago") into one mention of MDW."""
    city_ends = dict(city_spans)
    merged: list[tuple[int, str]] = []
    previous_end = 0
    for start, code in sorted(found):
        end = city_ends.get(start, start + 3)
        if merged and re.fullmatch(r"[\s,(/-]*", text[previous_end:start]):
            first_start, first = merged[-1]
            if first_start in city_ends and code in OTHER_AIRPORTS.get(first, ()):
                merged[-1] = (first_start, code)
                previous_end = end
                continue
            if start in city_ends and first in OTHER_AIRPORTS.get(code, ()):
                previous_end = end
                continue
        merged.append((start, code))
        previous_end = end
    return merged


def find_airports(text: str, airports: set[str], bare_code: bool = False) -> list[tuple[int, str]]:
    """Every airport mentioned, as (position in text, code), in order of appearance.

    bare_code: also accept a message that is only a lowercase code, such as "lax".
    """
    lower = text.lower()
    found: list[tuple[int, str]] = []
    city_spans: list[tuple[int, int]] = []
    for city, code in CITY_TO_AIRPORT.items():
        if code not in airports:
            continue
        for m in re.finditer(r"\b" + re.escape(city) + r"\b", lower):
            found.append((m.start(), code))
            city_spans.append(m.span())

    # Three-letter words that are codes; the "San" of "San Francisco" is not one.
    tokens = [m for m in re.finditer(r"\b[A-Za-z]{3}\b", text)
              if m.group(0).upper() in airports
              and not any(start <= m.start() < end for start, end in city_spans)]
    if bare_code and len(tokens) == 1 and tokens[0].group(0) == text.strip():
        return [(tokens[0].start(), text.strip().upper())]

    # A lowercase code also counts next to another airport: "atl to lax", "atl lax".
    spans = city_spans + [m.span() for m in tokens if m.group(0).lower() not in WORD_CODES]

    def beside_airport(m: re.Match) -> bool:
        gap = r"\s*(?:\s|-|>|→|\bto\b)\s*"
        return any(re.fullmatch(gap, lower[m.end():start]) or re.fullmatch(gap, lower[end:m.start()])
                   for start, end in spans)

    for m in tokens:
        token = m.group(0)
        if _is_weekday_not_airport(text, m):
            continue
        if token in ("JAN", "DEC") and re.match(r"\s+\d", text[m.end():]):
            continue                              # "JAN 5" is a date
        after_keyword = re.search(r"\b(from|to)\s*$", lower[:m.start()]) is not None
        if token.isupper() or (token.lower() not in WORD_CODES and (after_keyword or beside_airport(m))):
            found.append((m.start(), token.upper()))
    return _merge_city_and_airport(text, found, city_spans)


def assign_airports(text: str, airports: set[str], bare_slot: str = "origin",
                    bare_code: bool = False) -> dict:
    """Work out which airport is the origin and which is the destination.

    bare_slot says what a single airport without "from" or "to" means. It is
    "dest" when the chat already knows the origin and is waiting for the destination.
    """
    mentions = find_airports(text, airports, bare_code)
    if not mentions:
        return {}
    lower = text.lower()
    from_m = re.search(r"\bfrom\b", lower)
    # Airports right after "to" are destinations, in any order: "to Boston from Denver".
    after_to = [(p, c) for p, c in mentions if re.search(r"\bto\s+(?:the\s+)?$", lower[:p])]
    others = [(p, c) for p, c in mentions if (p, c) not in after_to]
    result = {}

    if from_m:
        origins = [c for p, c in others if p > from_m.start()]
        dests = [c for _, c in after_to] + [c for p, c in others if p < from_m.start()]
        to_m = re.search(r"\bto\b", lower[from_m.end():])
        if to_m:                                  # "from Boston to the west coast, LAX"
            dests += [c for p, c in others if p > from_m.end() + to_m.start()]
    elif after_to:
        # "ATL to LAX": the airport before "to" is the origin.
        origins = [c for p, c in others if p < after_to[0][0]]
        dests = [c for _, c in after_to]
    else:
        codes = [c for _, c in mentions]
        if len(set(codes)) == 1:
            # "to sunny Miami" is still a destination.
            slot = "dest" if re.search(r"\bto\b", lower[:mentions[0][0]]) else bare_slot
            return {slot: codes[0]}
        origins, dests = codes[:1], codes[1:]

    if origins:
        result["origin"] = origins[0]
    dest = next((c for c in dests if c != result.get("origin")), None)
    if dest:
        result["dest"] = dest
    return result


def find_unknown_places(text: str, airports: set[str], missing: list[str],
                        asked: str | None = None) -> dict[str, str]:
    """Places after "from" or "to" that we can't match to an airport, e.g. {"dest": "London"}.

    missing: details the chat still needs once this message is understood.
    asked: the airport slot the chat just asked about, so a bare "London" is its answer.
    """
    known = {p for p, _ in find_airports(text, airports)}

    def is_place(word: str) -> bool:
        lower = word.lower()
        return (lower not in NOT_A_PLACE and lower not in AIRLINE_WORDS and lower not in MONTHS
                and lower not in WORD_CODES - {"san"}
                and not any(re.fullmatch(day, lower) for day in WEEKDAY_PATTERNS))

    unknown: dict[str, str] = {}
    for m in re.finditer(r"\b(from|to)\s+(?=([A-Za-z]))", text, re.IGNORECASE):
        if m.end() in known:
            continue
        words = []
        for w in re.finditer(r"\s*([A-Za-z][\w'.-]*)", text[m.end():]):
            if w.start() != (words[-1][1] if words else 0) or not is_place(w.group(1)):
                break
            words.append((w.group(1), w.end()))
        if not words or any(m.end() <= p < m.end() + words[-1][1] for p in known):
            continue                              # "to sunny Miami" does name an airport
        # In lowercase it could be any verb ("to pay"), so only trust it for an airport we still
        # need, when we asked for it or the message names the other airport.
        slot = "origin" if m.group(1).lower() == "from" else "dest"
        if words[0][0][0].isupper() or (slot in missing and (slot == asked or known)):
            unknown.setdefault(slot, " ".join(w for w, _ in words[:3]).rstrip("."))
    if not unknown and not known and asked:
        bare = re.fullmatch(r"[A-Za-z][A-Za-z.'-]*(?:\s+[A-Za-z.'-]+){0,2}", text.strip())
        if bare and all(is_place(w) for w in text.split()):
            unknown[asked] = text.strip()
    return unknown


def find_date(text: str, today: date) -> date | None:
    lower = text.lower()

    m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", lower)
    if m:
        return _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))

    m = re.search(r"\b(" + MONTH_PATTERN + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b", lower)
    if m:
        return _with_year(MONTHS[m.group(1)], int(m.group(2)), m.group(3), today)

    m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(" + MONTH_PATTERN + r")\.?(?:,?\s+(\d{4}))?\b", lower)
    if m:
        return _with_year(MONTHS[m.group(2)], int(m.group(1)), m.group(3), today)

    m = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b", lower)      # US format: month/day
    if m:
        return _with_year(int(m.group(1)), int(m.group(2)), m.group(3), today)

    if "day after tomorrow" in lower:
        return today + timedelta(days=2)
    if re.search(r"\btomorrow\b", lower):
        return today + timedelta(days=1)
    if re.search(r"\btoday\b", lower):
        return today
    m = re.search(r"\bin (\d{1,3}) days?\b", lower)
    if m:
        return today + timedelta(days=int(m.group(1)))
    for i, name in enumerate(WEEKDAY_PATTERNS):
        for m in re.finditer(r"\b(?:" + name + r")\b", text, re.IGNORECASE):
            if m.group(0).upper() in ("SAT", "SUN") and not _is_weekday_not_airport(text, m):
                continue                                               # "to SAT" is San Antonio
            days = (i - today.weekday()) % 7                           # this coming weekday
            if days == 0 and re.search(r"\bnext\s+(?:" + name + r")\b", lower):
                days = 7                                               # "next friday" said on a Friday
            return today + timedelta(days=days)
    return None


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _with_year(month: int, day: int, year_text: str | None, today: date) -> date | None:
    """Without a year, use the next time that date comes around."""
    if year_text:
        return _safe_date(int(year_text), month, day)
    candidate = _safe_date(today.year, month, day)
    if candidate and candidate < today:
        candidate = _safe_date(today.year + 1, month, day)
    return candidate


def find_time(text: str) -> time | None:
    lower = text.lower()
    if re.search(r"\bnoon\b", lower):
        return time(12, 0)
    if re.search(r"\bmidnight\b", lower):
        return time(0, 0)
    m = re.search(r"(?<![\d.:])(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)", lower)
    if m:
        hour = int(m.group(1)) % 12
        if m.group(3).startswith("p"):
            hour += 12
        minute = int(m.group(2) or 0)
        if hour < 24 and minute < 60:
            return time(hour, minute)
    m = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", lower)     # 24-hour, e.g. 14:35
    if m:
        return time(int(m.group(1)), int(m.group(2)))
    return None


def find_hour_shift(text: str) -> int | None:
    """'2.5 hours later' -> +150, '1 hour 30 minutes earlier' -> -90 (in minutes)."""
    lower = re.sub(r"\b(\d+) and a half\b", r"\1.5", text.lower())
    lower = re.sub(r"\b(?:an?|1|one) hour and a half\b", "1.5 hours", lower)
    lower = re.sub(r"\bhalf (?:an? )?hour\b", "30 minutes", lower)
    number = r"(?<![\w.])(\d{1,3}(?:\.\d+)?|an?)\s*"
    m = re.search(r"(?:" + number + r"(?:hours?|hrs?)\s*(?:and\s+)?)?"
                  + number + r"(hours?|hrs?|minutes?|mins?)\s*(later|after|earlier|before)\b", lower)
    if not m:
        return None

    def value(word: str | None) -> float:
        return 0 if word is None else 1 if word in ("a", "an") else float(word)

    amount = round(value(m.group(1)) * 60 + value(m.group(2)) * (60 if m.group(3).startswith("h") else 1))
    return amount if m.group(4) in ("later", "after") else -amount


# ----------------------------------------------------------------------------
# 2. The conversation
# ----------------------------------------------------------------------------
REQUIRED = ["carrier", "origin", "dest", "date", "time"]
QUESTIONS = {
    "carrier": "Which airline is the flight with? (for example Delta, United or AA)",
    "origin": "Where are you flying **from**? (city or airport code, e.g. Atlanta or ATL)",
    "dest": "Where are you flying **to**?",
    "date": "What date is the flight? (for example tomorrow, Nov 20, or 2026-11-20)",
    "time": "What time is it scheduled to leave? (for example 9:30 am or 14:35)",
}


class FlightChat:
    """Holds one conversation. Call reply() with each message the user types."""

    def __init__(self, carriers: list[str], airports: list[str],
                 predict: Callable[[dict], dict], airline_names: dict[str, str],
                 today_fn: Callable[[], date] = date.today):
        self.carriers = carriers
        self.airports = set(airports)
        self.predict = predict
        self.airline_names = airline_names
        self.today_fn = today_fn
        self.reset()

    # ---- public --------------------------------------------------------
    def greeting(self) -> str:
        return ("Hi! I can estimate whether a US domestic flight will arrive **15+ minutes late**. "
                "Tell me about your flight in any words, for example:\n\n"
                "> *Delta from Atlanta to LAX tomorrow at 9:30 am*\n\n"
                "I'll ask for anything I'm missing. You can also ask follow-ups like "
                "*what if it leaves 2 hours later?* or *why?*")

    def reset(self) -> None:
        self.slots: dict = {"carrier": None, "origin": None, "dest": None,
                            "date": None, "time": None, "flight_num": None}
        self.last_answer: dict | None = None

    def reply(self, text: str) -> str:
        text = text.strip()
        lower = text.lower()
        if not text:
            return "Tell me about your flight, for example *United from Denver to Seattle on Friday at 6 pm*."

        if re.search(r"\b(start over|reset|new flight|clear)\b", lower):
            self.reset()
            return "Okay, starting over. " + self._ask_next()

        if re.search(r"\b(help|what can you do)\b", lower):
            return self._help()

        if re.search(r"\b(why|explain|reason|reasons)\b", lower):
            return self._explain()

        missing = self._missing()
        asked = missing[0] if missing and missing[0] in ("origin", "dest") else None
        updates = self._extract(text, asked)
        still_missing = [slot for slot in missing if slot not in updates]
        unknown = {slot: place
                   for slot, place in find_unknown_places(text, self.airports, still_missing, asked).items()
                   if slot not in updates}
        shift = find_hour_shift(text)
        if shift is not None and self.slots["time"] is not None:
            day = updates.get("date") or self.slots["date"]
            moved = datetime.combine(day or self.today_fn(), self.slots["time"]) + timedelta(minutes=shift)
            updates["time"] = moved.time()
            if day:
                updates["date"] = moved.date()       # the shift may cross midnight

        if not updates:
            if re.search(r"^(hi|hello|hey|hiya|good (morning|afternoon|evening))\b", lower):
                return self.greeting()
            if not unknown:
                return "Sorry, I didn't catch a flight detail in that. " + self._ask_next()

        # A flight number belongs to its airline: "what about Delta?" must not turn UA 100 into DL 100.
        if self.slots["carrier"] and updates.get("carrier", self.slots["carrier"]) != self.slots["carrier"]:
            updates.setdefault("flight_num", None)

        bad_date = "date" in updates and not (MIN_DATE <= updates["date"] <= MAX_DATE)
        if bad_date:
            del updates["date"]                      # keep the other details from the message
            if shift is not None and self.slots["time"] is not None:
                updates.pop("time", None)            # the shifted time belongs to the rejected date
        self.slots.update(updates)
        if self.slots["origin"] and self.slots["origin"] == self.slots["dest"]:
            self.slots["dest"] = None
            return ("The origin and destination can't be the same airport. "
                    "Where are you flying **to**?")
        if bad_date:
            return "I can check flights between 2023 and 2030 only. Which date should I use?"
        if unknown:
            return self._unknown_place(unknown)

        if self._missing():
            return self._summary_so_far() + self._ask_next()
        return self._answer()

    # ---- helpers -------------------------------------------------------
    def _unknown_place(self, unknown: dict[str, str]) -> str:
        places = " or ".join(f"*{place}*" for place in unknown.values())
        note = (f"I don't know a US airport for {places}. Try a big city nearby, "
                "or the 3-letter airport code, such as ATL.\n\n")
        if self._missing():
            return note + self._summary_so_far() + self._ask_next()
        return note + f"I still have {self.slots['origin']} → {self.slots['dest']} for your flight."

    def _extract(self, text: str, asked: str | None) -> dict:
        found: dict = {}
        carrier = find_airline(text, self.carriers)
        flight_num, flight_carrier = find_flight_number(text, self.carriers)
        if flight_carrier:
            carrier = flight_carrier
        if carrier:
            found["carrier"] = carrier
        if flight_num is not None:
            found["flight_num"] = flight_num
        waiting_for_dest = self.slots["origin"] and not self.slots["dest"]
        # Only when asked for an airport: otherwise "sat" means Saturday, not San Antonio (SAT).
        found.update(assign_airports(text, self.airports, "dest" if waiting_for_dest else "origin",
                                     bare_code=asked is not None))
        if len(text) == 3 and asked in found:
            return found                             # "sat" answered the airport question
        day = find_date(text, self.today_fn())
        if day:
            found["date"] = day
        clock = find_time(text)
        if clock:
            found["time"] = clock
        return found

    def _missing(self) -> list[str]:
        return [key for key in REQUIRED if self.slots[key] is None]

    def _ask_next(self) -> str:
        missing = self._missing()
        if not missing:
            return ""
        return QUESTIONS[missing[0]]

    def _summary_so_far(self) -> str:
        parts = []
        s = self.slots
        if s["carrier"]:
            name = self.airline_names.get(s["carrier"], s["carrier"])
            parts.append(f"{name} {s['carrier']}{s['flight_num']}" if s["flight_num"] else name)
        if s["origin"] or s["dest"]:
            parts.append(f"{s['origin'] or '?'} → {s['dest'] or '?'}")
        if s["date"]:
            parts.append(s["date"].strftime("%a %d %b %Y"))
        if s["time"]:
            parts.append(s["time"].strftime("%H:%M"))
        return ("Got it: " + ", ".join(parts) + ".\n\n") if parts else ""

    def _answer(self) -> str:
        s = self.slots
        result = self.predict({
            "carrier": s["carrier"], "origin": s["origin"], "dest": s["dest"],
            "flight_num": s["flight_num"], "date": s["date"], "time": s["time"],
        })
        self.last_answer = result
        name = self.airline_names.get(s["carrier"], s["carrier"])
        number = f" {s['carrier']}{s['flight_num']}" if s["flight_num"] else ""
        when = f"{s['date'].strftime('%a %d %b %Y')} at {s['time'].strftime('%H:%M')}"
        pct = round(result["probability"] * 100)
        warning = "" if result["route_known"] else (
            f"⚠️ I have no {s['origin']} → {s['dest']} flights in my 2023–2024 records, "
            "so this may not be a real nonstop route and the estimate is only a rough guess.\n\n")
        return (
            f"**{pct}% chance** ({result['label']}) that {name}{number} from "
            f"**{s['origin']} → {s['dest']}** on {when} arrives 15+ minutes late.\n\n"
            f"{warning}"
            f"Ask me to change anything, for example *what if it leaves 2 hours later?*, "
            f"*try friday*, or *why?* to see the reasons."
        )

    def _explain(self) -> str:
        if not self.last_answer:
            return "Tell me about a flight first, then I can explain the estimate."
        r = self.last_answer
        s = self.slots
        route_note = "" if r["route_known"] else " (overall average, no history for this route)"
        return (
            f"Here is what went into the estimate for **{s['origin']} → {s['dest']}**:\n\n"
            f"- Typical late rate for {self.airline_names.get(s['carrier'], s['carrier'])}: {r['carrier_rate']:.0%}\n"
            f"- Typical late rate for this route: {r['route_rate']:.0%}{route_note}\n"
            f"- Typical late rate leaving {s['origin']} around {s['time'].hour:02d}:00: {r['origin_hour_rate']:.0%}\n"
            f"- Weather at {s['origin']} ({r['weather_source']}): {r['weather_text']}\n\n"
            "The model combines these with the date, time and distance. "
            "Delays are noisy, so treat the result as a likelihood, not a guarantee."
        )

    def _help(self) -> str:
        return ("I can check how likely a flight is to arrive 15+ minutes late.\n\n"
                "- Give me the airline, the departure and arrival airports, the date and the time.\n"
                "- Flight numbers are optional (for example *AA 1234*).\n"
                "- Follow-ups: *what if it leaves 2 hours later?*, *try tomorrow*, *why?*, *start over*.")
