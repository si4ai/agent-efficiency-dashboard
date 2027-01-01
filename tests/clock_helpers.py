"""normalize wall-clock fields when comparing outputs across test runs."""

CLOCK_KEYS = {"generated_at", "first_seen", "last_seen", "resolved_at", "age_days"}


def normalize_clock_fields(value: object) -> object:
    if isinstance(value, dict):
        return {
            key: ("<normalized>" if key in CLOCK_KEYS else normalize_clock_fields(item))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [normalize_clock_fields(item) for item in value]
    return value
