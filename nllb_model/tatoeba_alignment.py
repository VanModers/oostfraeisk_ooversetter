"""English targets derived from German Tatoeba pairs."""
import re


def english_target(english, german, frisian):
    # Some translations use different forms of the same name. Change only
    # the English target and only when the correspondence is unambiguous.
    if (re.search(r"\bTom\b", english) and not re.search(r"\bThomas\b", english)
            and re.search(r"\bThomas\b", german) and not re.search(r"\bTom\b", german)):
        return re.sub(r"\bThomas\b", "Tom", frisian)
    return frisian
