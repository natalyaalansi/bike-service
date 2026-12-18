MIN_ACCURACY = 0.80


def passed(report):
    return report["accuracy"] >= MIN_ACCURACY and report["invalid_ok"] == 2
