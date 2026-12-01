"""Headline information level (plan Section 8): how much does the headline say about the coin's past 24 hours?

  explicit        states a price direction and a recent time window ("Bitcoin rises 8% in 24 hours", "SOL falls today")
  direction_only  states a price direction without a clear window ("Solana surges on ETF speculation")
  none            reports an event and no price move ("Ethereum developers announce network upgrade")

A written keyword rule, developed on February headline text only, with no return, model output or vendor tag looked
at. It is the primary classifier whatever its accuracy; its accuracy is measured on 200 human-labelled headlines.
The rule reads the headline field as stored (title plus the start of the summary).
"""
import re

UP = (r"ris(?:e|es|ing)|rose|surg(?:e|es|ed|ing)|jump(?:s|ed|ing)?|rall(?:y|ies|ied|ying)|climb(?:s|ed|ing)?|"
      r"gain(?:s|ed)?|soar(?:s|ed|ing)?|bounc(?:e|es|ed|ing)|recover(?:s|ed|ing)?|rebound(?:s|ed|ing)?|"
      r"spik(?:e|es|ed)|pump(?:s|ed)|reclaim(?:s|ed|ing)?|rocket(?:s|ed)|skyrocket(?:s|ed)|explod(?:es|ed)|"
      r"advanc(?:es|ed)|(?:edg|trad|mov|push)(?:es|ed|ing) higher|turns? green|breaks? above|broke above|"
      r"hits? (?:a )?(?:new |fresh )?(?:high|record|all-time high)|(?:new|fresh|record|weekly|monthly) highs?|"
      r"up \d+(?:\.\d+)?%|outperform(?:s|ed|ing)?")
DOWN = (r"fall(?:s|ing)?|fell|drop(?:s|ped|ping)?|slid(?:e|es|ing)?|slump(?:s|ed|ing)?|plung(?:e|es|ed|ing)|"
        r"tank(?:s|ed|ing)?|crash(?:es|ed|ing)?|dip(?:s|ped|ping)?|declin(?:e|es|ed|ing)|sink(?:s|ing)?|sank|"
        r"tumbl(?:e|es|ed|ing)|dump(?:s|ed|ing)?|slip(?:s|ped|ping)?|los(?:e|es|t|ing) \$?\d|retreat(?:s|ed|ing)?|"
        r"plummet(?:s|ed|ing)?|nosediv(?:e|es|ed)|bleed(?:s|ing)?|wipeout|bloodbath|sell-?off|"
        r"(?:new|fresh|multi-month|weekly|monthly) lows?|hits? (?:a )?(?:new |fresh )?low|breaks? below|broke below|"
        r"down \d+(?:\.\d+)?%|(?:edg|trad|mov|push)(?:es|ed|ing) lower|turns? red|in the red|underperform(?:s|ed|ing)?|"
        r"correct(?:s|ed)|pullback|pulls? back")
# A move verb preceded by one of these is a forecast or a question, not a reported move.
HEDGE = r"(?:could|may|might|will|would|can|to|set to|poised to|likely to|expected to|predict(?:s|ed)? (?:a )?|if|eyes?|targets?)"
WINDOW = (r"today|tonight|this morning|overnight|intraday|24 ?h(?:ours?|rs?)?|past day|last day|in a day|"
          r"on the day|daily|hours?|this session|in the session|session|(?:mon|tues|wednes|thurs|fri|satur|sun)day")

_up = re.compile(rf"\b(?:{UP})\b", re.I)
_down = re.compile(rf"\b(?:{DOWN})\b", re.I)
_hedged = re.compile(rf"\b{HEDGE}\s+(?:\w+\s+){{0,1}}$", re.I)
_window = re.compile(rf"\b(?:{WINDOW})\b", re.I)


def _moves(pattern, text):
    """Matches of a move pattern that are not hedged by a preceding modal or 'to'."""
    out = []
    for m in pattern.finditer(text):
        before = text[max(0, m.start() - 25):m.start()]
        if not _hedged.search(before):
            out.append(m.group(0))
    return out


def classify(text):
    """Return (level, stated_direction) for one headline text."""
    t = text or ""
    up, down = _moves(_up, t), _moves(_down, t)
    if up and down:
        direction = "mixed"
    elif up:
        direction = "up"
    elif down:
        direction = "down"
    else:
        return "none", "none"
    return ("explicit" if _window.search(t) else "direction_only"), direction
