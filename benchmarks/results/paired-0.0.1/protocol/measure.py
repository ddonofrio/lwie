"""Reject the process if either visit falls outside the declared host policy."""


def exclusion(start, end):
    for reading in (start, end):
        if "AC Power" not in reading["power"]:
            return "power"
        if reading["pressure"] != "1":
            return "pressure"
        expected = [
            "No thermal warning level",
            "No performance warning level",
            "No CPU power status",
        ]
        if not all(message in reading["thermal"] for message in expected):
            return "thermal"
    if (
        end["monotonic_ns"] <= start["monotonic_ns"]
        or abs(end["drift"] - start["drift"]) > 100_000_000
    ):
        return "clock"
    return None
